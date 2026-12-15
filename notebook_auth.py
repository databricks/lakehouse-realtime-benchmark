"""Resolve notebook credentials and provision a reusable benchmark service principal."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable
from urllib.parse import urlsplit

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound, PermissionDenied
from databricks.sdk.service import catalog as uc
from databricks.sdk.service import iam, sql

if __package__:
    from .run_benchmark import BenchmarkAccessDenied
else:
    from run_benchmark import BenchmarkAccessDenied


DEFAULT_AUTH_METHOD = "Create OAuth"
EXISTING_AUTH_METHOD = "Existing OAuth"
PAT_AUTH_METHOD = "PAT"
AUTH_METHODS = (DEFAULT_AUTH_METHOD, EXISTING_AUTH_METHOD, PAT_AUTH_METHOD)
OAUTH_SECRET_LIFETIME = "2592000s"
NEW_OAUTH_CREDENTIAL_TIMEOUT_SECONDS = 120
NEW_OAUTH_CREDENTIAL_POLL_SECONDS = 10


def normalize_auth_method(auth_method: str) -> str:
    """Validate the selected authentication dropdown value."""
    if isinstance(auth_method, str) and auth_method in AUTH_METHODS:
        return auth_method
    raise ValueError(f"04_authentication must be one of {AUTH_METHODS}")


def _setting(config: dict[str, Any], name: str, *, required: bool = True) -> str:
    value = config.get(name, "")
    if not isinstance(value, str) or (required and not value.strip()):
        requirement = "a nonempty string" if required else "a string"
        raise ValueError(f"ADVANCED_CONFIG[{name!r}] must be {requirement}")
    return value.strip()


def _read_secret(dbutils: Any, scope: str, key: str) -> str:
    try:
        value = dbutils.secrets.get(scope=scope, key=key)
    except Exception:
        # dbutils can raise Py4J errors, whereas SDK calls use DatabricksError.
        # Neither exception's representation belongs in notebook credential output.
        raise RuntimeError(
            "Unable to read the authentication secret. Check its scope/key and READ permission."
        ) from None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("The configured authentication secret must be nonempty")
    return value


def _validate_secret_name(value: str, label: str) -> None:
    if len(value) > 128 or not re.fullmatch(r"[A-Za-z0-9._@-]+", value):
        raise ValueError(
            f"{label} must be 1–128 characters using letters, digits, '.', '_', '@', or '-'"
        )


def _normalize_workspace_host(host: str) -> str:
    message = "Workspace host must be a bare hostname or an HTTPS workspace URL without a path"
    if not isinstance(host, str) or not host.strip():
        raise ValueError(message)
    value = host.strip()
    if any(character.isspace() for character in value):
        raise ValueError(message)
    try:
        parsed = urlsplit(value if "://" in value else f"https://{value}")
        hostname = parsed.hostname or ""
        valid_labels = all(
            re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
            for label in hostname.split(".")
        )
        valid = (
            parsed.scheme == "https" and hostname and len(hostname) <= 253 and valid_labels
            and parsed.username is None and parsed.password is None
            and parsed.port in (None, 443) and parsed.path in ("", "/")
            and parsed.netloc.lower() in (hostname, f"{hostname}:443")
            and not parsed.query and not parsed.fragment and "?" not in value and "#" not in value
        )
    except ValueError:
        raise ValueError(message) from None
    if not valid:
        raise ValueError(message)
    return f"https://{hostname}"


def _auth_result(mode: str, *, token: str | None = None, client_id: str | None = None,
                 client_secret: str | None = None, principal_id: str | None = None,
                 status: str = "existing", client: Any = None) -> dict[str, Any]:
    return {
        "auth_mode": mode, "token": token, "oauth_client_id": client_id,
        "oauth_client_secret": client_secret, "principal_id": principal_id,
        "created_or_reused": status, "_workspace_client": client,
    }


def _notebook_workspace_client(host_url: str, workspace_client: Any = None) -> Any:
    if workspace_client is None:
        try:
            # Default auth tries the interactive CLI before native runtime auth.
            # Jobs need the SDK's notebook provider without extracting its token.
            client = WorkspaceClient(host=host_url, auth_type="runtime")
        except Exception:
            raise RuntimeError(
                "Unable to initialize native notebook authentication. Run this helper inside "
                "a Databricks notebook with Databricks SDK runtime authentication available."
            ) from None
    else:
        client = workspace_client
    try:
        actual_host = _normalize_workspace_host(client.config.host)
    except (AttributeError, TypeError, ValueError):
        raise ValueError("The notebook SDK client must identify a valid workspace host") from None
    # Runtime authentication may replace the requested host with its own workspace.
    if actual_host != host_url:
        raise ValueError(
            "The native notebook authentication workspace does not match the requested notebook host; "
            "no benchmark resources were accessed."
        )
    return client


def _rollback_creation(client: Any, dbutils: Any, scope: str, principal_id: str | None,
                       credential_id: str | None, intended_values: dict[str, str]) -> bool:
    succeeded = True
    if principal_id and credential_id:
        try:
            client.service_principal_secrets_proxy.delete(principal_id, credential_id)
        except Exception:
            succeeded = False
    if principal_id:
        try:
            client.service_principals.delete(principal_id)
        except Exception:
            succeeded = False
    for key, expected in intended_values.items():
        try:
            keys = {item.key for item in client.secrets.list_secrets(scope)}
            if key in keys:
                if _read_secret(dbutils, scope, key) == expected:
                    client.secrets.delete_secret(scope, key)
                else:
                    succeeded = False
        except Exception:
            succeeded = False
    # Secret APIs have no compare-and-delete scope operation. Retain the scope
    # rather than risk deleting another writer's entries after a failed attempt.
    return succeeded


def resolve_notebook_auth(dbutils: Any, config: dict[str, Any], auth_method: str,
                          host: str, *, workspace_client: Any = None) -> dict[str, Any]:
    """Read selected credentials, or create and save one benchmark-owned OAuth pair.

    Creating credentials requires the notebook identity to manage service principals
    and secrets. Reuse is tied to a saved principal ID, never a display-name match.
    The create choice intentionally refuses pre-existing, unmarked scopes; use the
    existing-principal choice for credentials provisioned outside this helper.
    """
    if not isinstance(config, dict):
        raise ValueError("ADVANCED_CONFIG must be a dictionary")
    auth_method = normalize_auth_method(auth_method)
    host_url = _normalize_workspace_host(host)
    if auth_method == PAT_AUTH_METHOD:
        scope = _setting(config, "pat_secret_scope")
        key = _setting(config, "pat_token_key")
        _validate_secret_name(scope, "pat_secret_scope")
        _validate_secret_name(key, "pat_token_key")
        return _auth_result("pat", token=_read_secret(dbutils, scope, key))

    scope = _setting(config, "oauth_secret_scope")
    client_id = _setting(config, "oauth_client_id", required=False)
    secret_key = _setting(config, "oauth_client_secret_key")
    id_key = _setting(config, "oauth_client_id_key", required=not client_id)
    _validate_secret_name(scope, "oauth_secret_scope")
    _validate_secret_name(secret_key, "oauth_client_secret_key")
    if id_key:
        _validate_secret_name(id_key, "oauth_client_id_key")
    if id_key and id_key == secret_key:
        raise ValueError("OAuth client ID and client secret must use different secret keys")
    if auth_method == EXISTING_AUTH_METHOD:
        client_id = client_id or _read_secret(dbutils, scope, id_key)
        secret = _read_secret(dbutils, scope, secret_key)
        return _auth_result("oauth-m2m", client_id=client_id, client_secret=secret)

    if client_id:
        raise ValueError(
            "oauth_client_id is for the existing-principal choice. "
            "Clear it to create benchmark credentials."
        )
    name = _setting(config, "oauth_service_principal_name")
    marker_key = f"{id_key}-benchmark-principal-id"
    _validate_secret_name(marker_key, "benchmark principal marker key")
    if secret_key == marker_key:
        raise ValueError("OAuth client secret key conflicts with the benchmark principal marker")
    client = _notebook_workspace_client(host_url, workspace_client)

    try:
        scopes = {item.name for item in client.secrets.list_scopes()}
        if scope in scopes:
            keys = {item.key for item in client.secrets.list_secrets(scope)}
            if not {id_key, secret_key, marker_key} <= keys:
                raise ValueError(
                    "The OAuth secret scope already exists without a complete benchmark-owned pair. "
                    "Use the existing-principal choice or a new scope; no values were overwritten."
                )
            client_id = _read_secret(dbutils, scope, id_key)
            secret = _read_secret(dbutils, scope, secret_key)
            principal_id = _read_secret(dbutils, scope, marker_key)
            try:
                principal = client.service_principals.get(principal_id)
            except NotFound:
                raise ValueError(
                    "The saved benchmark service principal no longer exists. "
                    "Use a new secret scope or ask an admin to restore the principal."
                ) from None
            except PermissionDenied:
                raise RuntimeError(
                    "Unable to inspect the saved benchmark service principal. "
                    "Ask a workspace admin to verify it before reusing this OAuth pair."
                ) from None
            if principal.active is not True or principal.application_id != client_id:
                raise ValueError(
                    "Saved benchmark credentials do not identify an active matching service principal"
                )
            if principal.display_name != name:
                raise ValueError(
                    "Saved benchmark service principal name differs from the configured name"
                )
            return _auth_result("oauth-m2m", client_id=client_id, client_secret=secret,
                                principal_id=principal_id, status="reused", client=client)

        if list(client.service_principals.list(filter=f"displayName eq {json.dumps(name)}")):
            raise ValueError(
                "A service principal with the configured benchmark name already exists. "
                "Use the existing-principal choice or choose a different benchmark name."
            )
    except (ValueError, RuntimeError):
        raise
    except Exception:
        raise RuntimeError(
            "Unable to inspect benchmark credentials. "
            "Verify service-principal and secret-scope permissions."
        ) from None

    print(
        "Create OAuth will now create and save the following benchmark resources:\n"
        f"  - Service principal display name: {name}\n"
        f"  - Secret scope: {scope}\n"
        f"  - Secret keys: {id_key} (client ID), {secret_key} (client secret), "
        f"{marker_key} (principal ID marker)\n"
        f"  - OAuth client secret lifetime: {int(OAUTH_SECRET_LIFETIME.rstrip('s')) // 86400} days\n"
        "  - Workspace entitlement: databricks-sql-access\n"
        "  - Grants to the new principal, as needed: warehouse CAN_USE; catalog USE_CATALOG; "
        "schema USE_SCHEMA and SELECT"
    )
    principal_id = credential_id = None
    scope_created = False
    scope_creation_attempted = False
    intended_values: dict[str, str] = {}
    try:
        # A new scope is the ownership boundary: never overwrite a caller's existing pair.
        scope_creation_attempted = True
        client.secrets.create_scope(scope)
        scope_created = True
        principal = client.service_principals.create(
            display_name=name, active=True,
            entitlements=[iam.ComplexValue(value="databricks-sql-access")],
        )
        principal_id = principal.id
        client_id = principal.application_id
        if not principal_id or not client_id or principal.active is not True:
            raise RuntimeError("Service-principal creation returned incomplete metadata")
        credential = client.service_principal_secrets_proxy.create(
            principal_id, lifetime=OAUTH_SECRET_LIFETIME,
        )
        credential_id = credential.id
        if not credential_id or not credential.secret:
            raise RuntimeError("OAuth credential creation returned incomplete metadata")
        intended_values = {
            id_key: client_id, secret_key: credential.secret, marker_key: principal_id,
        }
        for key, value in intended_values.items():
            client.secrets.put_secret(scope, key, string_value=value)
        if any(_read_secret(dbutils, scope, key) != value
               for key, value in intended_values.items()):
            raise RuntimeError("Saved benchmark credentials changed during provisioning")
        return _auth_result("oauth-m2m", client_id=client_id, client_secret=credential.secret,
                            principal_id=principal_id, status="created", client=client)
    except Exception:
        cleaned_up = not scope_created or _rollback_creation(
            client, dbutils, scope, principal_id, credential_id, intended_values,
        )
        if scope_creation_attempted and not scope_created:
            # An API timeout can arrive after the scope was created. With no
            # ownership marker, deleting that scope could remove another writer's data.
            detail = (
                "Secret-scope creation may have succeeded despite the error. "
                "Inspect the configured scope before retrying; no new principal was returned."
            )
        elif cleaned_up:
            detail = (
                "Known new credentials and saved values were removed; "
                "inspect the retained secret scope "
                "and configured principal name before retrying, including any unconfirmed creation."
            )
        else:
            detail = (
                "Cleanup was incomplete; inspect the configured benchmark principal "
                "and secret scope before retrying."
            )
        raise RuntimeError(
            "Unable to create and save benchmark OAuth credentials. "
            "Verify service-principal creation "
            f"and secret-scope MANAGE permissions. {detail}"
        ) from None


def ensure_benchmark_access(auth: dict[str, Any], warehouse_id: str, catalog: str,
                            schema: str, *,
                            check_access: Callable[[frozenset[str] | None], None]) -> dict[str, str]:
    """Repair missing helper-owned access, preserving every already-usable grant."""
    attempts: dict[str, str] = {}
    granted_resources: set[str] = set()
    credential_deadline = (
        time.monotonic() + NEW_OAUTH_CREDENTIAL_TIMEOUT_SECONDS
        if auth.get("created_or_reused") == "created" else None
    )
    while True:
        try:
            check_access(frozenset(granted_resources) if granted_resources else None)
            return {**attempts, "access": "verified by SQL as the selected OAuth principal"}
        except RuntimeError as error:
            # New M2M secrets can briefly return invalid_client while they propagate.
            # Retrying is restricted to the pair created in this notebook run.
            detail = str(error).lower()
            credential_pending = (
                detail.startswith("oauth readiness check failed for warehouse ")
                and ("invalid_client" in detail or "401" in detail)
            )
            if credential_deadline is None or not credential_pending:
                raise
            remaining = credential_deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    "The new OAuth credential was not usable within "
                    f"{NEW_OAUTH_CREDENTIAL_TIMEOUT_SECONDS} seconds. "
                    "Check principal and secret propagation before retrying."
                ) from None
            time.sleep(min(NEW_OAUTH_CREDENTIAL_POLL_SECONDS, remaining))
        except BenchmarkAccessDenied as error:
            # Saved scope values can be modified by another scope manager. Only
            # the principal created in this invocation has provenance strong
            # enough for this notebook to grant missing data or warehouse access.
            if auth.get("created_or_reused") != "created" or not auth.get("principal_id"):
                raise
            resource = "schema" if error.resource_type == "table" else error.resource_type
            if resource in attempts:
                raise BenchmarkAccessDenied(
                    error.resource_type, error.resource_name,
                    f"{error} Grant attempt: {attempts[resource]}. "
                    "Ask the resource owner to grant the missing access to "
                    f"service principal {auth['oauth_client_id']}.",
                ) from None
            status = grant_benchmark_access(
                auth, warehouse_id, catalog, schema, resources={resource},
            )
            attempts.update(status)
            if status[resource].endswith("granted"):
                granted_resources.add(resource)


def grant_benchmark_access(auth: dict[str, Any], warehouse_id: str,
                            catalog: str, schema: str, *,
                            resources: set[str] | None = None) -> dict[str, str]:
    """Grant the principal just created for this run only its selected resources."""
    principal_id = auth.get("principal_id")
    if auth.get("created_or_reused") != "created" or not principal_id:
        return {"access": "unchanged: use the existing principal or PAT owner's permissions"}
    for name, value in (("warehouse_id", warehouse_id), ("catalog", catalog), ("schema", schema)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be nonempty before granting benchmark access")
    client = auth["_workspace_client"]
    application_id = auth["oauth_client_id"]
    resources = {"warehouse", "catalog", "schema"} if resources is None else resources
    if not resources <= {"warehouse", "catalog", "schema"}:
        raise ValueError("Unsupported benchmark grant resource")
    status = {}
    for resource in ("warehouse", "catalog", "schema"):
        if resource not in resources:
            continue
        name, permissions = {
            "warehouse": (warehouse_id, "CAN_USE"),
            "catalog": (catalog, "USE_CATALOG"),
            "schema": (f"{catalog}.{schema}", "USE_SCHEMA and SELECT"),
        }[resource]
        try:
            if resource == "warehouse":
                client.warehouses.update_permissions(warehouse_id, access_control_list=[
                    sql.WarehouseAccessControlRequest(
                        service_principal_name=application_id,
                        permission_level=sql.WarehousePermissionLevel.CAN_USE,
                    )
                ])
            else:
                privileges = ([uc.Privilege.USE_CATALOG] if resource == "catalog"
                              else [uc.Privilege.USE_SCHEMA, uc.Privilege.SELECT])
                client.grants.update(resource, name, changes=[
                    uc.PermissionsChange(principal=application_id, add=privileges)
                ])
            status[resource] = f"{permissions} granted"
        except PermissionDenied:
            status[resource] = (
                f"direct {permissions} grant denied on {name}; access must be verified by SQL"
            )
        except Exception as error:
            # SDK exception messages can contain credentials. Report the operation and type only.
            raise RuntimeError(
                f"Unable to grant {permissions} on {resource} {name} "
                f"({type(error).__name__}); no benchmark was started."
            ) from None
    return status
