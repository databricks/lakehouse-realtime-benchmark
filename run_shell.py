#!/usr/bin/env python3
"""Run the bundled Lakehouse//RT workload and write CSV and JSON results.

Settings resolve from a CLI flag, a nonblank environment variable, a literal
config.env entry, then a built-in default. The configuration file is data;
it is never evaluated as shell or Python code.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


CONFIG_KEYS = frozenset({
    "HOST", "WORKLOAD", "CATALOG", "SCHEMA", "WAREHOUSE_ID", "RUNS", "PROFILE",
    "USE_CACHED_RESULT", "USE_OAUTH", "OUTDIR", "COMMENT",
})
WORKLOADS = ("tpch_sf1", "tpch_sf10", "tpch_sf100", "tpch_sf1000")
CACHE_STATES = {"false": "disabled", "true": "enabled", "omit": "unchanged"}


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        if "argument --config: expected one argument" in message:
            message = "--config requires a file path"
        elif "argument --use-oauth: expected one argument" in message:
            message = "--use-oauth requires true or false"
        elif "argument --use-oauth: invalid choice" in message:
            message = "--use-oauth must be true or false"
        super().error(message)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = _ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", help="Literal KEY=VALUE file (source run.sh defaults to config.env)")
    parser.add_argument("--host", help="Workspace host (default: DATABRICKS_HOST, then HOST)")
    parser.add_argument("--workload", help="tpch_sf1, tpch_sf10, tpch_sf100, or tpch_sf1000")
    parser.add_argument("--warehouse-id", help="Lakehouse//RT warehouse ID")
    parser.add_argument("--catalog", help="Catalog containing the benchmark tables (default: main)")
    parser.add_argument("--schema", help="Schema (default: benchmark_<workload>)")
    parser.add_argument("--profile", help="Named OAuth M2M or PAT profile")
    parser.add_argument("--use-oauth", choices=("true", "false"), metavar="{true,false}",
                        help="OAuth M2M (default: true) or PAT")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--use-cached-result", action="store_true",
                       help="Enable result reuse (disabled by default)")
    cache.add_argument("--omit-cache-setting", action="store_true",
                       help="Diagnostic: send no result-cache setting")
    parser.add_argument("--allow-non-realtime-control", action="store_true",
                        help="Allow a diagnostic DBSQL control run")
    parser.add_argument("--runs", help="Repetitions per query (minimum/default: 3)")
    parser.add_argument("--outdir", help="Result directory (default: results beside run.sh, "
                        "or in the current directory for the installed command)")
    parser.add_argument("--comment", help="Comment saved in summary JSON")

    # argparse treats option-looking text as a new flag. The old shell accepted
    # `--comment --config` literally, so preserve that one free-text case.
    raw = list(sys.argv[1:] if argv is None else argv)
    for index in range(len(raw) - 1):
        if raw[index] == "--comment" and raw[index + 1].startswith("--"):
            raw[index:index + 2] = ["--comment=" + raw[index + 1]]
            break
    return parser.parse_args(raw)


def _load_config(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        with path.open(encoding="utf-8") as config:
            for line_number, line in enumerate(config, 1):
                try:
                    parts = shlex.split(line, comments=True, posix=True)
                except ValueError:
                    raise ValueError(f"invalid quoting in config line {line_number}") from None
                if not parts:
                    continue
                if len(parts) != 1 or "=" not in parts[0]:
                    raise ValueError(
                        f"invalid config line {line_number} (expected KEY=VALUE)"
                    )
                key, value = parts[0].split("=", 1)
                if key not in CONFIG_KEYS or not re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
                    raise ValueError(f"unsupported config key on line {line_number}")
                if "\x00" in value:
                    raise ValueError(f"invalid config value on line {line_number}")
                values[key] = value
    except (OSError, UnicodeError) as error:
        raise ValueError(f"unable to read configuration file {path}: {error}") from None
    return values


def _setting(name: str, cli: str | None, environment: dict[str, str],
             config: dict[str, str], default: str = "") -> str:
    if cli is not None:
        return cli
    return environment.get(name) or config.get(name) or default


def _source_dir() -> Path:
    # An installed console script uses the caller's directory for results.
    # The source run.sh keeps its established beside-script defaults.
    return Path.cwd() if __package__ else Path(__file__).resolve().parent


def _module_command(module: str) -> list[str]:
    if __package__:
        return [sys.executable, "-m", f"{__package__}.{module}"]
    return [sys.executable, str(Path(__file__).resolve().parent / f"{module}.py")]


def _nonempty(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _exit_code(returncode: int) -> int:
    return returncode if returncode >= 0 else 128 - returncode


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    base_dir = _source_dir()
    if args.config == "":
        print("Error: --config requires a file path", file=sys.stderr)
        return 1
    # Never trust a config.env found in the caller's working directory. An
    # installed CLI reads a config file only when the caller selects it.
    config_path = (Path(args.config) if args.config is not None else
                   base_dir / "config.env" if not __package__ else None)
    if args.config is not None and not config_path.is_file():
        print(f"Error: configuration file not found: {config_path}", file=sys.stderr)
        return 1
    try:
        config = _load_config(config_path) if config_path and config_path.is_file() else {}
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if config_path and config_path.is_file():
        print(f"==> loaded config: {config_path}", file=sys.stderr)

    environment = os.environ.copy()
    for key, value in config.items():
        if key == "HOST" and environment.get("DATABRICKS_HOST"):
            continue
        if not environment.get(key):
            environment[key] = value

    workload = _setting("WORKLOAD", args.workload, environment, config)
    host = (args.host if args.host is not None else
            environment.get("DATABRICKS_HOST") or environment.get("HOST"))
    warehouse_id = _setting("WAREHOUSE_ID", args.warehouse_id, environment, config)
    catalog = _setting("CATALOG", args.catalog, environment, config, "main")
    schema = _setting("SCHEMA", args.schema, environment, config)
    profile = _setting("PROFILE", args.profile, environment, config)
    runs = _setting("RUNS", args.runs, environment, config, "3")
    use_oauth = _setting("USE_OAUTH", args.use_oauth, environment, config, "true")
    outdir = _setting("OUTDIR", args.outdir, environment, config, str(base_dir / "results"))
    comment = _setting("COMMENT", args.comment, environment, config)
    cache_mode = ("true" if args.use_cached_result else "omit" if args.omit_cache_setting
                  else _setting("USE_CACHED_RESULT", None, environment, config, "false"))

    if use_oauth not in ("true", "false"):
        print("Error: --use-oauth must be true or false", file=sys.stderr)
        return 1
    if cache_mode not in CACHE_STATES:
        print("Error: USE_CACHED_RESULT must be false, true, or omit", file=sys.stderr)
        return 1
    if workload not in WORKLOADS:
        print("Error: --workload must be one of " + "|".join(WORKLOADS), file=sys.stderr)
        return 1
    if not warehouse_id:
        print("Error: WAREHOUSE_ID is required. Use a Lakehouse//RT warehouse ID.",
              file=sys.stderr)
        print("  AWS docs: https://docs.databricks.com/aws/en/compute/sql-warehouse/create",
              file=sys.stderr)
        return 1
    if not catalog:
        print("Error: CATALOG is required. Select a catalog explicitly.", file=sys.stderr)
        return 1
    schema = schema or f"benchmark_{workload}"

    if __package__:
        from . import run_benchmark as benchmark
    else:
        import run_benchmark as benchmark
    kind, scale, _ = benchmark.parse_workload(workload)
    test_id = benchmark.make_test_id(kind, f"sf{scale}" if scale else None)
    output_dir = Path(outdir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(f"Error: unable to create result directory {output_dir}: {error}", file=sys.stderr)
        return 1
    csv_path = output_dir / f"{test_id}.csv"
    json_path = output_dir / f"{test_id}.json"

    print(f"==> test_id={test_id}  workload={workload}  catalog={catalog} schema={schema} "
          f"warehouse={warehouse_id}  profile={profile or '-'}", file=sys.stderr)
    runner = [*_module_command("run_benchmark"), "--warehouse", warehouse_id,
              "--catalog", catalog, "--schema", schema, "--workload", workload,
              "--use-oauth", use_oauth, "--runs", runs, "--test-id", test_id,
              "--output", str(csv_path)]
    if host:
        runner.extend(("--host", host))
    if cache_mode == "true":
        runner.append("--use-cached-result")
    elif cache_mode == "omit":
        runner.append("--omit-cache-setting")
    if profile:
        runner.extend(("--profile", profile))
    if args.allow_non_realtime_control:
        runner.append("--allow-non-realtime-control")
    try:
        run_status = _exit_code(subprocess.run(runner, env=environment, check=False).returncode)
    except OSError as error:
        print(f"Error: unable to start benchmark: {error}", file=sys.stderr)
        return 1
    if not _nonempty(csv_path):
        if run_status:
            return run_status
        print(f"Error: benchmark did not write results to {csv_path}", file=sys.stderr)
        return 1

    formatter = [*_module_command("format_results"), "--input", str(csv_path),
                 "--output", str(json_path), "--runner", "databricks-sql-connector",
                 "--cache", CACHE_STATES[cache_mode]]
    activity_path = Path(str(csv_path) + ".activity.json")
    if _nonempty(activity_path):
        formatter.extend(("--activity-file", str(activity_path)))
    warehouse_check_path = Path(str(csv_path) + ".warehouse.json")
    if _nonempty(warehouse_check_path):
        formatter.extend(("--warehouse-check-file", str(warehouse_check_path)))
    if comment:
        formatter.append("--comment=" + comment)
    try:
        format_status = _exit_code(subprocess.run(formatter, env=environment,
                                                  check=False).returncode)
    except OSError as error:
        print(f"Error: unable to format benchmark results: {error}", file=sys.stderr)
        return run_status or 1
    if run_status:
        print(f"Error: benchmark failed; inspect the saved results in {output_dir}",
              file=sys.stderr)
        return run_status
    if format_status:
        return format_status
    print(f"==> done: {json_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
