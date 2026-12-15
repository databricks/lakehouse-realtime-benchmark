"""Exercise credential lifecycle against an in-memory external workspace API."""

import copy
import json
import re
from types import SimpleNamespace

import pytest
from databricks.sdk.errors import NotFound, PermissionDenied

import notebook_auth as na
import run_benchmark as rb


CONFIG = {
    "oauth_secret_scope": "public-benchmark-oauth",
    "oauth_client_id": "",
    "oauth_client_id_key": "client-id",
    "oauth_client_secret_key": "client-secret",
    "oauth_service_principal_name": "Public benchmark harness",
    "pat_secret_scope": "benchmark-pat",
    "pat_token_key": "token",
}


class FakeWorkspaceClient:
    """Only Databricks's external API and secret storage are substituted."""

    def __init__(self):
        self.config = SimpleNamespace(host="https://workspace.example", auth_type="runtime")
        self.scopes = {}
        self.principals = {}
        self.credentials = {}
        self.credential_creations = 0
        self.warehouse_permissions = {}
        self.granted = {}
        self.fail_write = None
        self.conflicting_write = False
        self.deny_create = False
        self.deny_warehouse = False
        self.deny_catalog = False
        self.deny_schema = False
        self.secrets = SimpleNamespace(
            list_scopes=lambda: [SimpleNamespace(name=name) for name in self.scopes],
            list_secrets=lambda scope: [SimpleNamespace(key=key) for key in self.scopes[scope]],
            create_scope=self.create_scope,
            put_secret=self.put_secret,
            delete_secret=lambda scope, key: self.scopes[scope].pop(key),
        )
        self.service_principals = SimpleNamespace(
            list=self.list_principals, create=self.create_principal,
            get=lambda principal_id: self.principals[principal_id],
            delete=lambda principal_id: self.principals.pop(principal_id),
        )
        self.service_principal_secrets_proxy = SimpleNamespace(
            create=self.create_credential,
            delete=lambda principal_id, credential_id: self.credentials.pop(credential_id),
        )
        self.warehouses = SimpleNamespace(update_permissions=self.update_warehouse_permissions)
        self.grants = SimpleNamespace(update=self.update_grants)
        self.dbutils = SimpleNamespace(secrets=SimpleNamespace(
            get=lambda *, scope, key: self.scopes[scope][key],
        ))

    def create_scope(self, scope):
        if scope in self.scopes:
            raise RuntimeError("Scope already exists")
        self.scopes[scope] = {}

    def put_secret(self, scope, key, *, string_value):
        if key == self.fail_write:
            if self.conflicting_write:
                self.scopes[scope][key] = "other-writer-value"
            raise RuntimeError(f"External error contains {string_value}")
        self.scopes[scope][key] = string_value

    def list_principals(self, *, filter):
        name = json.loads(filter.removeprefix("displayName eq "))
        return [principal for principal in self.principals.values() if principal.display_name == name]

    def create_principal(self, *, display_name, active, entitlements):
        if self.deny_create:
            raise PermissionDenied("Not allowed to create service principals")
        number = len(self.principals) + 1
        principal = SimpleNamespace(id=f"principal-{number}", application_id=f"client-{number}",
                                    display_name=display_name, active=active,
                                    entitlements=entitlements)
        self.principals[principal.id] = principal
        return principal

    def create_credential(self, principal_id, *, lifetime):
        self.credential_creations += 1
        credential = SimpleNamespace(id=f"credential-{self.credential_creations}",
                                     secret="test-client-secret", lifetime=lifetime)
        self.credentials[credential.id] = credential
        return credential

    def update_warehouse_permissions(self, warehouse_id, *, access_control_list):
        if self.deny_warehouse:
            raise PermissionDenied("Warehouse CAN_MANAGE permission missing")
        for item in access_control_list:
            self.warehouse_permissions.setdefault(warehouse_id, {})[item.service_principal_name] = (
                item.permission_level.value
            )

    def update_grants(self, securable_type, full_name, *, changes):
        if securable_type == "catalog" and self.deny_catalog:
            raise PermissionDenied("Catalog MANAGE permission missing")
        if securable_type == "schema" and self.deny_schema:
            raise PermissionDenied("Schema MANAGE permission missing")
        for change in changes:
            self.granted.setdefault((securable_type, full_name, change.principal), set()).update(
                privilege.value for privilege in change.add
            )


def resolve(workspace, method=na.DEFAULT_AUTH_METHOD, config=None):
    return na.resolve_notebook_auth(workspace.dbutils, config or CONFIG, method, "workspace.example",
                                    workspace_client=workspace)


@pytest.mark.parametrize("auth_method", [
    na.DEFAULT_AUTH_METHOD,
])
def test_create_saves_complete_pair_and_marker_then_reuses_without_new_credential(auth_method):
    workspace = FakeWorkspaceClient()
    created = resolve(workspace, auth_method)

    assert created["auth_mode"] == "oauth-m2m"
    assert created["token"] is None
    assert created["created_or_reused"] == "created"
    assert workspace.scopes["public-benchmark-oauth"] == {
        "client-id": "client-1", "client-secret": "test-client-secret",
        "client-id-benchmark-principal-id": "principal-1",
    }
    assert workspace.credentials["credential-1"].lifetime == "2592000s"
    assert [item.value for item in workspace.principals["principal-1"].entitlements] == [
        "databricks-sql-access"
    ]

    reused = resolve(workspace, auth_method)
    assert reused["created_or_reused"] == "reused"
    assert reused["oauth_client_id"] == created["oauth_client_id"]
    assert reused["oauth_client_secret"] == created["oauth_client_secret"]
    assert workspace.credential_creations == 1
    assert len(workspace.principals) == 1


@pytest.mark.parametrize("saved", [
    {}, {"client-id": "old-client"},
    {"client-id": "old-client", "client-secret": "old-secret"},
    {"unrelated": "preserve-me"},
])
def test_existing_scope_without_owned_complete_pair_is_never_overwritten(saved):
    workspace = FakeWorkspaceClient()
    workspace.scopes["public-benchmark-oauth"] = saved.copy()

    with pytest.raises(ValueError, match="existing-principal choice"):
        resolve(workspace)

    assert workspace.scopes["public-benchmark-oauth"] == saved
    assert workspace.principals == {}
    assert workspace.credentials == {}


@pytest.mark.parametrize("attribute,value", [
    ("active", False), ("application_id", "different-client"),
    ("display_name", "different-name"),
])
def test_reuse_rejects_changed_or_disabled_saved_principal(attribute, value):
    workspace = FakeWorkspaceClient()
    resolve(workspace)
    setattr(workspace.principals["principal-1"], attribute, value)

    with pytest.raises(ValueError):
        resolve(workspace)

    assert workspace.credential_creations == 1
    assert workspace.scopes["public-benchmark-oauth"]["client-secret"] == "test-client-secret"


@pytest.mark.parametrize("failure, message", [
    (NotFound("missing"), "no longer exists"),
    (PermissionDenied("denied"), "Ask a workspace admin"),
])
def test_reuse_reports_missing_or_unreadable_saved_principal(failure, message):
    workspace = FakeWorkspaceClient()
    resolve(workspace)
    workspace.service_principals.get = lambda _principal_id: (_ for _ in ()).throw(failure)

    with pytest.raises((ValueError, RuntimeError), match=message) as error:
        resolve(workspace)

    assert "test-client-secret" not in str(error.value)
    assert workspace.credential_creations == 1
    assert len(workspace.principals) == 1
    assert len(workspace.credentials) == 1


def test_duplicate_display_name_is_not_adopted_as_benchmark_owned():
    workspace = FakeWorkspaceClient()
    workspace.create_principal(display_name=CONFIG["oauth_service_principal_name"], active=True,
                               entitlements=[])

    with pytest.raises(ValueError, match="already exists"):
        resolve(workspace)

    assert workspace.scopes == {}
    assert len(workspace.principals) == 1
    assert workspace.credentials == {}


@pytest.mark.parametrize("direct_id", ["", "existing-client"])
@pytest.mark.parametrize("auth_method", [
    na.EXISTING_AUTH_METHOD,
])
def test_existing_oauth_resolves_pair_without_provisioning_or_changing_access(direct_id, auth_method):
    workspace = FakeWorkspaceClient()
    workspace.scopes["public-benchmark-oauth"] = {
        "client-id": "existing-client", "client-secret": "existing-secret",
    }
    before = copy.deepcopy(workspace.scopes)
    config = {**CONFIG, "oauth_client_id": direct_id}
    if direct_id:
        config["oauth_client_id_key"] = ""

    auth = resolve(workspace, auth_method, config)
    grants = na.grant_benchmark_access(auth, "warehouse", "main", "benchmark_tpch_sf1")

    assert auth["oauth_client_id"] == "existing-client"
    assert auth["oauth_client_secret"] == "existing-secret"
    assert auth["principal_id"] is None
    assert grants["access"].startswith("unchanged")
    assert workspace.scopes == before
    assert workspace.principals == workspace.credentials == workspace.granted == {}


@pytest.mark.parametrize("auth_method", [
    na.PAT_AUTH_METHOD,
])
def test_pat_reads_explicit_secret_and_never_uses_notebook_context_token(auth_method):
    workspace = FakeWorkspaceClient()
    workspace.scopes["benchmark-pat"] = {"token": "test-personal-access-token"}

    auth = resolve(workspace, auth_method)

    assert auth["auth_mode"] == "pat"
    assert auth["token"] == "test-personal-access-token"
    assert auth["oauth_client_id"] is auth["oauth_client_secret"] is None
    assert workspace.principals == workspace.credentials == {}


def test_secret_storage_failure_revokes_created_pair_without_exposing_secret():
    workspace = FakeWorkspaceClient()
    workspace.fail_write = "client-secret"

    with pytest.raises(RuntimeError, match="Unable to create and save") as error:
        resolve(workspace)

    assert "test-client-secret" not in str(error.value)
    assert workspace.principals == workspace.credentials == {}
    assert workspace.scopes == {"public-benchmark-oauth": {}}


def test_ambiguous_scope_creation_failure_reports_unknown_outcome_without_deletion():
    workspace = FakeWorkspaceClient()

    def create_then_timeout(scope):
        workspace.scopes[scope] = {}
        raise TimeoutError("response lost after create")

    workspace.secrets.create_scope = create_then_timeout

    with pytest.raises(RuntimeError, match="creation may have succeeded"):
        resolve(workspace)

    assert workspace.scopes == {"public-benchmark-oauth": {}}
    assert workspace.principals == workspace.credentials == {}


def test_storage_failure_does_not_delete_another_writers_saved_value():
    workspace = FakeWorkspaceClient()
    workspace.fail_write = "client-secret"
    workspace.conflicting_write = True

    with pytest.raises(RuntimeError, match="Cleanup was incomplete"):
        resolve(workspace)

    assert workspace.principals == workspace.credentials == {}
    assert workspace.scopes["public-benchmark-oauth"] == {"client-secret": "other-writer-value"}


def test_creation_permission_failure_does_not_fall_back_to_notebook_token():
    workspace = FakeWorkspaceClient()
    workspace.deny_create = True

    with pytest.raises(RuntimeError, match="service-principal creation"):
        resolve(workspace)

    assert workspace.principals == workspace.credentials == {}
    assert workspace.scopes == {"public-benchmark-oauth": {}}


@pytest.mark.parametrize("overrides", [
    {"oauth_secret_scope": "bad scope"},
    {"oauth_client_id_key": "x" * 128},
    {"oauth_client_secret_key": "client-id"},
    {"oauth_service_principal_name": ""},
    {"oauth_client_id": "do-not-adopt"},
])
def test_invalid_create_configuration_is_rejected_before_creating_resources(overrides):
    workspace = FakeWorkspaceClient()

    with pytest.raises(ValueError):
        resolve(workspace, config={**CONFIG, **overrides})

    assert workspace.scopes == workspace.principals == workspace.credentials == {}


def test_helper_owned_principal_gets_only_selected_benchmark_resource_grants():
    workspace = FakeWorkspaceClient()
    auth = resolve(workspace)
    status = na.grant_benchmark_access(auth, "warehouse", "main", "benchmark_tpch_sf1")

    assert workspace.warehouse_permissions == {"warehouse": {"client-1": "CAN_USE"}}
    assert workspace.granted == {
        ("catalog", "main", "client-1"): {"USE_CATALOG"},
        ("schema", "main.benchmark_tpch_sf1", "client-1"): {"USE_SCHEMA", "SELECT"},
    }
    assert status["catalog"] == "USE_CATALOG granted"


def test_reused_pair_cannot_grant_directly_from_saved_scope_marker():
    workspace = FakeWorkspaceClient()
    resolve(workspace)
    reused = resolve(workspace)

    status = na.grant_benchmark_access(
        reused, "warehouse", "main", "benchmark_tpch_sf1",
    )

    assert status["access"].startswith("unchanged")
    assert workspace.granted == workspace.warehouse_permissions == {}


def test_catalog_grant_denial_is_reported_as_unverified_inherited_access():
    workspace = FakeWorkspaceClient()
    auth = resolve(workspace)
    workspace.deny_catalog = True

    status = na.grant_benchmark_access(auth, "warehouse", "main", "benchmark_tpch_sf1")

    assert "direct USE_CATALOG grant denied" in status["catalog"]
    assert "must be verified by SQL" in status["catalog"]
    assert ("catalog", "main", "client-1") not in workspace.granted
    assert workspace.granted[("schema", "main.benchmark_tpch_sf1", "client-1")] == {
        "USE_SCHEMA", "SELECT"
    }


def test_schema_grant_denial_requires_sql_validation_without_claiming_access():
    workspace = FakeWorkspaceClient()
    auth = resolve(workspace)
    workspace.deny_schema = True

    status = na.grant_benchmark_access(auth, "warehouse", "main", "benchmark_tpch_sf1")

    assert "grant denied" in status["schema"]
    assert "must be verified by SQL" in status["schema"]
    assert ("schema", "main.benchmark_tpch_sf1", "client-1") not in workspace.granted


@pytest.fixture
def effective_access_workspace(monkeypatch):
    """Substitute external SQL/management APIs; run both access helpers unchanged."""
    workspace = FakeWorkspaceClient()
    auth = resolve(workspace)
    workspace.warehouse_permissions = {"warehouse": {"client-1": "CAN_MANAGE"}}
    workspace.granted = {
        ("catalog", "main", "client-1"): {"USE_CATALOG"},
        ("schema", "main.benchmark_tpch_sf1", "client-1"): {"USE_SCHEMA", "SELECT"},
    }
    workspace.executed = []
    workspace.connection_error = None
    workspace.query_error = None
    workspace.schema_error = None
    workspace.deny_catalog = workspace.deny_schema = True

    class Cursor:
        def __init__(self):
            self.catalog_selected = False

        def execute(self, statement):
            workspace.executed.append(statement)
            if workspace.query_error:
                raise RuntimeError(workspace.query_error)
            if statement.startswith("USE CATALOG"):
                assert re.fullmatch(r"USE CATALOG `(?:[^`]|``)+`", statement)
                self.catalog_selected = True
                target, privilege = ("catalog", "main", "client-1"), "USE_CATALOG"
            elif statement.startswith("USE SCHEMA"):
                assert self.catalog_selected, "Select the catalog before selecting its schema"
                if not re.fullmatch(r"USE SCHEMA `(?:[^`]|``)+`", statement):
                    raise RuntimeError(
                        "[UC_INVALID_NAMESPACE] Nested or empty namespaces are not supported "
                        "in Unity Catalog. SQLSTATE: 0AKUC"
                    )
                if workspace.schema_error:
                    raise RuntimeError(workspace.schema_error)
                target, privilege = ("schema", "main.benchmark_tpch_sf1", "client-1"), "USE_SCHEMA"
            elif statement.startswith("SELECT *"):
                target, privilege = ("schema", "main.benchmark_tpch_sf1", "client-1"), "SELECT"
            else:
                return
            if privilege not in workspace.granted.get(target, set()):
                raise RuntimeError(f"[INSUFFICIENT_PERMISSIONS] Missing {privilege}. SQLSTATE: 42501")

        def fetchall(self):
            return []

        def close(self):
            pass

    class Connection:
        def cursor(self):
            return Cursor()

        def close(self):
            pass

    class Connector:
        @staticmethod
        def connect(**kwargs):
            assert kwargs["oauth_client_id"] == "client-1"
            assert kwargs["oauth_client_secret"] == "test-client-secret"
            assert "access_token" not in kwargs
            if workspace.connection_error:
                raise RuntimeError(workspace.connection_error)
            if not workspace.warehouse_permissions.get("warehouse", {}).get("client-1"):
                raise RuntimeError("HTTP 403: insufficient permissions on the requested warehouse")
            return Connection()

    monkeypatch.setattr(rb, "_import_dbsql", lambda: Connector)

    def check_access(granted_resource):
        rb.wait_for_oauth_warehouse_access(
            "workspace.example", "warehouse", "main", "benchmark_tpch_sf1",
            auth["oauth_client_id"], auth["oauth_client_secret"],
            tables=("region", "lineitem"), timeout_seconds=1 if granted_resource else 0,
            retry_resource=granted_resource,
        )

    return workspace, auth, check_access


def test_reused_effective_access_preserves_management_without_any_grants(effective_access_workspace):
    workspace, auth, check_access = effective_access_workspace
    auth = resolve(workspace)
    workspace.deny_warehouse = True
    before = copy.deepcopy(workspace.granted)

    status = na.ensure_benchmark_access(
        auth, "warehouse", "main", "benchmark_tpch_sf1", check_access=check_access,
    )

    assert set(status) == {"access"}
    assert workspace.warehouse_permissions == {"warehouse": {"client-1": "CAN_MANAGE"}}
    assert workspace.granted == before
    assert workspace.executed[-2:] == [
        "SELECT * FROM `main`.`benchmark_tpch_sf1`.`region` LIMIT 0",
        "SELECT * FROM `main`.`benchmark_tpch_sf1`.`lineitem` LIMIT 0",
    ]


def test_reused_pair_cannot_auto_grant_missing_warehouse_access(effective_access_workspace):
    workspace, _auth, check_access = effective_access_workspace
    auth = resolve(workspace)
    workspace.warehouse_permissions.clear()
    before_grants = copy.deepcopy(workspace.granted)

    with pytest.raises(rb.BenchmarkAccessDenied, match="CAN_USE"):
        na.ensure_benchmark_access(
            auth, "warehouse", "main", "benchmark_tpch_sf1", check_access=check_access,
        )

    assert auth["created_or_reused"] == "reused"
    assert workspace.warehouse_permissions == {}
    assert workspace.granted == before_grants


def test_new_oauth_pair_retries_credential_propagation_without_grants(monkeypatch):
    workspace = FakeWorkspaceClient()
    auth = resolve(workspace)
    now = [0.0]
    monkeypatch.setattr(na, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
    ))
    attempts = []

    def check_access(granted_resource):
        attempts.append(granted_resource)
        if len(attempts) < 3:
            raise RuntimeError(
                "OAuth readiness check failed for warehouse warehouse: 401 invalid_client"
            )

    status = na.ensure_benchmark_access(
        auth, "warehouse", "main", "benchmark_tpch_sf1", check_access=check_access,
    )

    assert status == {"access": "verified by SQL as the selected OAuth principal"}
    assert attempts == [None, None, None]
    assert now[0] == 20
    assert workspace.granted == workspace.warehouse_permissions == {}


@pytest.mark.parametrize("created_or_reused", ["created", "reused"])
def test_new_oauth_retry_is_bounded_and_reused_pairs_fail_immediately(
    monkeypatch, created_or_reused,
):
    workspace = FakeWorkspaceClient()
    auth = resolve(workspace)
    auth["created_or_reused"] = created_or_reused
    now = [0.0]
    monkeypatch.setattr(na, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
    ))
    attempts = []

    def check_access(granted_resource):
        attempts.append(granted_resource)
        raise RuntimeError(
            "OAuth readiness check failed for warehouse warehouse: 401 invalid_client"
        )

    with pytest.raises(RuntimeError, match=(
        "not usable within" if created_or_reused == "created" else "invalid_client"
    )):
        na.ensure_benchmark_access(
            auth, "warehouse", "main", "benchmark_tpch_sf1", check_access=check_access,
        )

    assert len(attempts) == (13 if created_or_reused == "created" else 1)
    assert now[0] == (120 if created_or_reused == "created" else 0)
    assert workspace.granted == workspace.warehouse_permissions == {}


def test_new_warehouse_gets_access_without_regranting_existing_schema(effective_access_workspace):
    workspace, auth, check_access = effective_access_workspace
    workspace.warehouse_permissions.clear()

    status = na.ensure_benchmark_access(
        auth, "warehouse", "main", "benchmark_tpch_sf1", check_access=check_access,
    )

    assert status["warehouse"] == "CAN_USE granted"
    assert set(status) == {"warehouse", "access"}
    assert workspace.warehouse_permissions == {"warehouse": {"client-1": "CAN_USE"}}


def test_new_principal_repairs_each_missing_resource_without_waiting_for_unrelated_grants(
    effective_access_workspace, monkeypatch,
):
    workspace, auth, check_access = effective_access_workspace
    workspace.warehouse_permissions.clear()
    workspace.granted.clear()
    workspace.deny_catalog = workspace.deny_schema = False

    def unexpected_wait(seconds):
        raise AssertionError("Only the grant just applied may need a propagation wait")

    monkeypatch.setattr(rb.time, "sleep", unexpected_wait)
    status = na.ensure_benchmark_access(
        auth, "warehouse", "main", "benchmark_tpch_sf1", check_access=check_access,
    )

    assert set(status) == {"warehouse", "catalog", "schema", "access"}
    assert workspace.granted == {
        ("catalog", "main", "client-1"): {"USE_CATALOG"},
        ("schema", "main.benchmark_tpch_sf1", "client-1"): {"USE_SCHEMA", "SELECT"},
    }


def test_all_prior_grants_remain_eligible_for_propagation_wait():
    workspace = FakeWorkspaceClient()
    auth = resolve(workspace)
    checked = []

    def check_access(granted_resources):
        checked.append(granted_resources)
        if len(checked) == 1:
            raise rb.BenchmarkAccessDenied("warehouse", "warehouse", "CAN_USE pending")
        if len(checked) == 2:
            raise rb.BenchmarkAccessDenied("catalog", "main", "USE_CATALOG pending")

    result = na.ensure_benchmark_access(
        auth, "warehouse", "main", "benchmark_tpch_sf1", check_access=check_access,
    )

    assert checked == [None, frozenset({"warehouse"}),
                       frozenset({"warehouse", "catalog"})]
    assert result["warehouse"] == "CAN_USE granted"
    assert result["catalog"] == "USE_CATALOG granted"


def test_missing_table_read_access_fails_with_resource_and_owner_action(effective_access_workspace):
    workspace, auth, check_access = effective_access_workspace
    workspace.granted[("schema", "main.benchmark_tpch_sf1", "client-1")].remove("SELECT")

    with pytest.raises(rb.BenchmarkAccessDenied, match="Ask the resource owner") as error:
        na.ensure_benchmark_access(
            auth, "warehouse", "main", "benchmark_tpch_sf1", check_access=check_access,
        )

    assert error.value.resource_type == "table"
    assert error.value.resource_name == "main.benchmark_tpch_sf1.region"
    assert "SELECT" in str(error.value)
    assert "service principal client-1" in str(error.value)
    assert "test-client-secret" not in str(error.value)
    assert workspace.warehouse_permissions == {"warehouse": {"client-1": "CAN_MANAGE"}}


def test_missing_select_is_repaired_on_schema_without_changing_warehouse(effective_access_workspace):
    workspace, auth, check_access = effective_access_workspace
    workspace.granted[("schema", "main.benchmark_tpch_sf1", "client-1")].remove("SELECT")
    workspace.deny_schema = False

    status = na.ensure_benchmark_access(
        auth, "warehouse", "main", "benchmark_tpch_sf1", check_access=check_access,
    )

    assert set(status) == {"schema", "access"}
    assert workspace.granted[("schema", "main.benchmark_tpch_sf1", "client-1")] == {
        "USE_SCHEMA", "SELECT",
    }
    assert workspace.warehouse_permissions == {"warehouse": {"client-1": "CAN_MANAGE"}}


@pytest.mark.parametrize("failure", ["HTTP 401: invalid test-client-secret", "HTTP 503: unavailable"])
def test_authentication_and_service_errors_do_not_attempt_grants(effective_access_workspace, failure):
    workspace, auth, check_access = effective_access_workspace
    auth = resolve(workspace)
    workspace.connection_error = failure
    before = copy.deepcopy(workspace.granted)

    with pytest.raises(RuntimeError, match="readiness check failed") as error:
        na.ensure_benchmark_access(
            auth, "warehouse", "main", "benchmark_tpch_sf1", check_access=check_access,
        )

    assert "test-client-secret" not in str(error.value)
    assert workspace.granted == before
    assert workspace.warehouse_permissions == {"warehouse": {"client-1": "CAN_MANAGE"}}


def test_invalid_namespace_does_not_retry_or_attempt_grants(effective_access_workspace, monkeypatch):
    workspace, auth, check_access = effective_access_workspace
    workspace.schema_error = (
        "[UC_INVALID_NAMESPACE] Nested or empty namespaces are not supported "
        "in Unity Catalog. SQLSTATE: 0AKUC"
    )
    before = copy.deepcopy(workspace.granted)

    def unexpected_sleep(seconds):
        raise AssertionError("A namespace failure must not wait for permission propagation")

    monkeypatch.setattr(rb.time, "sleep", unexpected_sleep)
    with pytest.raises(
        RuntimeError,
        match=r"readiness check failed for schema main.benchmark_tpch_sf1:.*UC_INVALID_NAMESPACE",
    ):
        na.ensure_benchmark_access(
            auth, "warehouse", "main", "benchmark_tpch_sf1", check_access=check_access,
        )

    assert workspace.executed == [
        "SELECT 1", "USE CATALOG `main`", "USE SCHEMA `benchmark_tpch_sf1`",
    ]
    assert workspace.granted == before
    assert workspace.warehouse_permissions == {"warehouse": {"client-1": "CAN_MANAGE"}}


def test_existing_oauth_access_failure_does_not_modify_permissions(effective_access_workspace):
    workspace, auth, check_access = effective_access_workspace
    auth["principal_id"] = None
    workspace.warehouse_permissions.clear()

    with pytest.raises(rb.BenchmarkAccessDenied, match="CAN_USE"):
        na.ensure_benchmark_access(
            auth, "warehouse", "main", "benchmark_tpch_sf1", check_access=check_access,
        )

    assert workspace.warehouse_permissions == {}


def test_missing_secret_error_does_not_expose_external_exception_details():
    dbutils = SimpleNamespace(secrets=SimpleNamespace(
        get=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("sensitive external details")),
    ))

    with pytest.raises(RuntimeError, match="READ permission") as error:
        na.resolve_notebook_auth(dbutils, CONFIG, na.PAT_AUTH_METHOD, "workspace.example")

    assert "sensitive external details" not in str(error.value)


@pytest.mark.parametrize("host", [
    "workspace.example", "https://workspace.example/", " https://WORKSPACE.example:443 ",
])
def test_default_sdk_client_is_bound_to_the_selected_notebook_workspace(monkeypatch, host):
    selected = FakeWorkspaceClient()
    ambient = FakeWorkspaceClient()
    constructor_hosts = []

    def client_factory(**kwargs):
        constructor_hosts.append(kwargs.get("host"))
        return selected if kwargs.get("host") == "https://workspace.example" else ambient

    monkeypatch.setattr(na, "WorkspaceClient", client_factory)

    auth = na.resolve_notebook_auth(selected.dbutils, CONFIG, na.DEFAULT_AUTH_METHOD, host)

    assert constructor_hosts == ["https://workspace.example"]
    assert auth["oauth_client_id"] == selected.scopes["public-benchmark-oauth"]["client-id"]
    assert len(selected.principals) == 1
    assert ambient.scopes == ambient.principals == {}


@pytest.fixture
def notebook_workspace_sdk(monkeypatch):
    workspace = FakeWorkspaceClient()
    runtime = {"host": "https://workspace.example", "available": True, "requests": []}

    # Substitute the external SDK at its public constructor boundary. Live validation
    # covers the SDK's runtime provider; these tests cover the harness's auth selection.
    def client_factory(**kwargs):
        runtime["requests"].append(kwargs)
        if kwargs.get("auth_type") != "runtime":
            raise RuntimeError("The Databricks CLI is only supported for interactive use")
        if not runtime["available"]:
            raise RuntimeError("Native runtime authentication is unavailable")
        workspace.config = SimpleNamespace(host=runtime["host"], auth_type=kwargs["auth_type"])
        return workspace

    monkeypatch.setattr(na, "WorkspaceClient", client_factory)
    return workspace, runtime


def test_job_requests_runtime_auth_without_interactive_cli_fallback(notebook_workspace_sdk):
    workspace, runtime = notebook_workspace_sdk

    auth = na.resolve_notebook_auth(workspace.dbutils, CONFIG, na.DEFAULT_AUTH_METHOD,
                                    "workspace.example")

    assert auth["created_or_reused"] == "created"
    assert auth["token"] is None
    assert workspace.credential_creations == 1
    assert workspace.scopes["public-benchmark-oauth"]["client-id"] == auth["oauth_client_id"]
    assert auth["_workspace_client"].config.auth_type == "runtime"
    assert runtime["requests"] == [{"host": "https://workspace.example", "auth_type": "runtime"}]


def test_runtime_workspace_override_is_rejected_before_accessing_resources(notebook_workspace_sdk):
    workspace, runtime = notebook_workspace_sdk
    runtime["host"] = "https://different-workspace.example"

    with pytest.raises(ValueError, match="does not match"):
        na.resolve_notebook_auth(workspace.dbutils, CONFIG, na.DEFAULT_AUTH_METHOD,
                                 "workspace.example")

    assert workspace.scopes == workspace.principals == workspace.credentials == {}


def test_missing_native_runtime_auth_fails_without_interactive_cli_fallback(notebook_workspace_sdk):
    workspace, runtime = notebook_workspace_sdk
    runtime["available"] = False

    with pytest.raises(RuntimeError, match="native notebook authentication") as error:
        na.resolve_notebook_auth(workspace.dbutils, CONFIG, na.DEFAULT_AUTH_METHOD,
                                 "workspace.example")

    assert "interactive" not in str(error.value)
    assert workspace.scopes == workspace.principals == workspace.credentials == {}
    assert runtime["requests"] == [{"host": "https://workspace.example", "auth_type": "runtime"}]


def test_injected_client_for_another_workspace_is_rejected_without_mutation():
    workspace = FakeWorkspaceClient()
    workspace.config.host = "https://different-workspace.example"

    with pytest.raises(ValueError, match="does not match"):
        resolve(workspace)

    assert workspace.scopes == workspace.principals == workspace.credentials == {}


@pytest.mark.parametrize("host", [
    None, "", "http://workspace.example", "https://user:password@workspace.example",
    "https://workspace.example/path", "https://workspace.example?query=value",
    "https://workspace.example#fragment", "bad host", "https://workspace.example:bad",
    "https://workspace.example:444", "https://-invalid.example", "https://workspace..example",
    "https://workspace.example:", "https://work\nspace.example",
])
def test_invalid_workspace_host_is_rejected_before_sdk_or_secret_access(monkeypatch, host):
    workspace = FakeWorkspaceClient()

    def forbidden_client(**kwargs):
        raise AssertionError("Invalid workspace host must not initialize the external SDK")

    def forbidden_secret(**kwargs):
        raise AssertionError("Invalid workspace host must not read external secrets")

    monkeypatch.setattr(na, "WorkspaceClient", forbidden_client)
    dbutils = SimpleNamespace(secrets=SimpleNamespace(get=forbidden_secret))

    with pytest.raises(ValueError, match="Workspace host"):
        na.resolve_notebook_auth(dbutils, CONFIG, na.DEFAULT_AUTH_METHOD, host)
    with pytest.raises(ValueError, match="Workspace host"):
        na.resolve_notebook_auth(dbutils, CONFIG, na.EXISTING_AUTH_METHOD, host,
                                 workspace_client=workspace)

    assert workspace.scopes == workspace.principals == workspace.credentials == {}


@pytest.mark.parametrize("selection", [
    "Create a benchmark service principal (OAuth M2M)",
    "Use an existing service principal (OAuth M2M)",
    "Use a personal access token (PAT)",
    "Runtime token", "", None,
])
def test_unsupported_auth_selection_fails_without_creating_resources(selection):
    workspace = FakeWorkspaceClient()

    with pytest.raises(ValueError, match="04_authentication must be one of"):
        resolve(workspace, selection)

    assert workspace.scopes == {}
    assert workspace.principals == {}
    assert workspace.credentials == {}


def test_create_prints_resources_and_grants_before_first_creation(capsys):
    workspace = FakeWorkspaceClient()
    order = []
    original_create_scope = workspace.create_scope

    def create_scope(scope):
        order.append(capsys.readouterr().out)
        original_create_scope(scope)

    workspace.secrets.create_scope = create_scope
    resolve(workspace, na.DEFAULT_AUTH_METHOD)

    message = order[0]
    for expected in ("public-benchmark-oauth", "client-id (client ID)", "client-secret (client secret)",
                     "client-id-benchmark-principal-id (principal ID marker)", "30 days",
                     "databricks-sql-access", "CAN_USE",
                     "USE_CATALOG", "USE_SCHEMA and SELECT", "Service principal display name"):
        assert expected in message
    assert "test-client-secret" not in message
    # Reuse does not create anything, so it prints nothing.
    capsys.readouterr()
    resolve(workspace, na.DEFAULT_AUTH_METHOD)
    assert "will now create" not in capsys.readouterr().out
