import argparse
import json
from pathlib import Path
import re
import sqlite3

from . import VERSION
from .ledger import Ledger, ServiceError


def service_token(path, parser):
    token = path.read_bytes().strip()
    if not re.fullmatch(rb"[A-Za-z0-9._~-]{32,256}", token):
        parser.error("token files must contain one 32 to 256 character service token")
    return token


def configure_shadow(path, ledger, cases, viewer, executor, parser):
    from .api import unique_fields
    from .memory import shape
    from .shadow import ShadowCapture

    try:
        config = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
        shape(config, ("capture", "database", "key_file", "prediction_token_file", "outcome_token_file"))
        directory = path.resolve().parent
        database = (directory / config["database"]).resolve()
        if database == ledger.resolve():
            parser.error("shadow capture requires a separate database")
        roles = ("prediction_token_file", "outcome_token_file")
        tokens = tuple(service_token(directory / config[role], parser) for role in roles)
        if len({viewer, executor, *tokens}) != 4:
            parser.error("shadow capture requires distinct credentials")
        scopes = config["capture"].get("scopes") if isinstance(config["capture"], dict) else None
        if not isinstance(scopes, list) or any(not isinstance(scope, str) or scope not in cases for scope in scopes):
            parser.error("shadow capture must name registered schema scopes")
        with (directory / config["key_file"]).open("rb") as key:
            capture = ShadowCapture(database, config["capture"], key.read(33))
        return capture, tokens
    except (OSError, RuntimeError, ValueError, TypeError, sqlite3.Error, ServiceError) as exc:
        parser.error("invalid shadow capture configuration" + (f": {exc.message}" if isinstance(exc, ServiceError) else ""))


def open_schema_journal(database, cases, minimum_revisions):
    from rtm_model.schema_journal import SchemaJournal

    if minimum_revisions is None:
        return SchemaJournal(Ledger(database), cases)
    if not database.is_file():
        raise ValueError("Schema recovery requires an existing ledger.")

    from .api import unique_fields

    try:
        minimum = json.loads(minimum_revisions.read_bytes(), object_pairs_hook=unique_fields)
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError("Could not read the minimum scope revisions file.") from exc
    if not isinstance(minimum, dict) or minimum.keys() != cases.keys():
        raise ValueError("Minimum revisions must specify a revision for each declared scope.")
    revisions, expected_prefixes = {}, {}
    for name, value in minimum.items():
        revision = value
        if isinstance(value, dict) and value.keys() == {"revision", "prefix_sha256"}:
            fingerprint = value["prefix_sha256"]
            if not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-f]{64}", fingerprint):
                raise ValueError("Could not read the minimum scope revisions file.")
            revision = value["revision"]
            expected_prefixes[name] = value
        if type(revision) is not int or not 0 <= revision < 2**63:
            raise ValueError("Minimum revisions must specify an integer revision for each declared scope.")
        revisions[name] = revision

    try:
        journal = SchemaJournal(Ledger(database), cases, create=False)
        if expected_prefixes:
            restored, prefixes = journal.audit(prefix_revisions={name: revisions[name] for name in expected_prefixes})
        else:
            restored, prefixes = journal.audit(), {}
    except (KeyError, OSError, RuntimeError, ValueError, sqlite3.Error, ServiceError) as exc:
        raise ValueError("Schema recovery ledger audit failed.") from exc
    if restored.keys() != minimum.keys():
        raise ValueError("The recovered scopes must match the schema declaration.")
    stale = sorted(name for name, revision in revisions.items() if restored[name] < revision)
    if stale:
        raise ValueError(f"Recovered scope revisions are below the configured minimum for {', '.join(stale)}.")
    divergent = sorted(name for name, expected in expected_prefixes.items() if prefixes.get(name) != expected)
    if divergent:
        raise ValueError(f"Recovered evidence prefix differs for {', '.join(divergent)}.")
    return journal


def main():
    parser = argparse.ArgumentParser(prog="rtm-service")
    parser.add_argument("--version", action="version", version=VERSION)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--db", type=Path, required=True)
    serve.add_argument("--checkpoint", type=Path, required=True)
    serve.add_argument("--token-file", type=Path, required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8787)
    serve.add_argument("--threads", type=int, default=4)
    serve.add_argument("--ssl-certfile", type=Path)
    serve.add_argument("--ssl-keyfile", type=Path)
    serve.add_argument("--schema-manifest", type=Path)
    serve.add_argument("--memory-weights", type=Path)
    serve.add_argument("--axis-memory-weights", type=Path)
    serve.add_argument("--revision-memory-weights", type=Path)
    serve.add_argument("--executor-token-file", type=Path)
    serve.add_argument("--minimum-scope-revisions", type=Path)
    serve.add_argument("--chat-model")
    serve.add_argument("--chat-digest")
    serve.add_argument("--chat-port", type=int, default=11434)
    serve.add_argument("--chat-workflow-manifest", type=Path)
    serve.add_argument("--shadow-config", type=Path)
    serve.add_argument("--versioned-execution-scope", action="append", default=[])
    backup = commands.add_parser("backup")
    backup.add_argument("--db", type=Path, required=True)
    backup.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--db", type=Path, required=True)
    audit_schema = commands.add_parser("audit-schema")
    audit_schema.add_argument("--db", type=Path, required=True)
    audit_schema.add_argument("--schema-manifest", type=Path, required=True)
    audit_schema.add_argument("--checkpoint", type=Path, required=True)
    audit_schema.add_argument("--memory-weights", type=Path, required=True)
    audit_schema.add_argument("--axis-memory-weights", type=Path)
    audit_schema.add_argument("--revision-memory-weights", type=Path)
    audit_schema.add_argument("--with-prefixes", action="store_true")
    export_shadow = commands.add_parser("export-shadow")
    export_shadow.add_argument("--db", type=Path, required=True)
    export_shadow.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "export-shadow":
        from .shadow import export

        try:
            print(json.dumps(export(args.db, args.output), sort_keys=True))
        except (OSError, RuntimeError, ValueError, sqlite3.Error, ServiceError):
            parser.error("could not publish the shadow snapshot; ensure it has completed attempts and the output is new")
        return
    if args.command == "backup":
        if not args.db.is_file():
            parser.error("backup requires an existing ledger")
        Ledger(args.db).backup(args.output)
        return
    if args.command == "audit":
        if not args.db.is_file():
            parser.error("audit requires an existing ledger")
        from .memory import MemoryEngine
        from .model import proposal

        print(json.dumps(Ledger(args.db).audit(MemoryEngine(proposal(), None).apply), sort_keys=True))
        return
    if args.command == "audit-schema":
        if not args.db.is_file():
            parser.error("audit-schema requires an existing ledger")
        from rtm_model.schema_journal import SchemaJournal
        from rtm_model.schema_manifest import load_cases

        cases = load_cases(args.schema_manifest, args.checkpoint, args.memory_weights,
                           axis_memory_weights=args.axis_memory_weights, revision_memory_weights=args.revision_memory_weights)
        journal = SchemaJournal(Ledger(args.db), cases, create=False)
        result = journal.audit(prefix_revisions={})[1] if args.with_prefixes else journal.audit()
        print(json.dumps(result, sort_keys=True))
        return

    token = service_token(args.token_file, parser)
    if not (1 <= args.port <= 65535 and 1 <= args.threads <= 32):
        parser.error("port or thread count is outside the supported range")
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        parser.error("configure both TLS certificate and key")
    schema = (args.schema_manifest, args.memory_weights, args.executor_token_file)
    if any(schema) and not all(schema):
        parser.error("schema service requires --schema-manifest, --memory-weights and --executor-token-file")
    if args.axis_memory_weights and not all(schema):
        parser.error("axis memory weights require the durable schema service")
    if args.revision_memory_weights and not all(schema):
        parser.error("revision memory weights require the durable schema service")
    if args.shadow_config and not all(schema):
        parser.error("shadow capture requires the durable schema service")
    if args.versioned_execution_scope and not all(schema):
        parser.error("versioned execution requires the durable schema service")
    if args.minimum_scope_revisions and not all(schema):
        parser.error("minimum scope revisions require the durable schema service")
    chat_backend = workflow_contract = None
    if args.chat_model is not None or args.chat_digest is not None:
        if not args.schema_manifest or not args.chat_model or not args.chat_digest:
            parser.error("chat requires schema mode and both --chat-model and --chat-digest")
        from .chat import LocalChat

        try:
            chat_backend = LocalChat(args.chat_model, args.chat_digest, args.chat_port)
        except ValueError as exc:
            parser.error(str(exc))
    if args.chat_workflow_manifest:
        if chat_backend is None:
            parser.error("the workflow manifest requires configured local chat")
        from .workflow_summary import WorkflowContract

        try:
            workflow_contract = WorkflowContract.load(args.chat_workflow_manifest)
        except (OSError, ValueError, ServiceError) as exc:
            parser.error(f"invalid chat workflow manifest: {exc}")

    import uvicorn

    if args.schema_manifest:
        from rtm_model.schema_http import schema_app
        from rtm_model.schema_manifest import load_cases

        executor = service_token(args.executor_token_file, parser)
        if executor == token:
            parser.error("the forecast and executor tokens must differ")
        cases = load_cases(args.schema_manifest, args.checkpoint, args.memory_weights, threads=args.threads,
                           axis_memory_weights=args.axis_memory_weights, revision_memory_weights=args.revision_memory_weights)
        try:
            journal = (open_schema_journal(args.db, cases, args.minimum_scope_revisions)
                       if args.minimum_scope_revisions else None)
            shadow, roles = (configure_shadow(args.shadow_config, args.db, cases, token, executor, parser)
                             if args.shadow_config else (None, ()))
            if journal is None:
                journal = open_schema_journal(args.db, cases, None)
            app = schema_app(cases, token, journal=journal, executor_token=executor,
                             chat_backend=chat_backend, workflow_contract=workflow_contract, shadow=shadow, shadow_tokens=roles,
                             versioned_scopes=args.versioned_execution_scope)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        from .api import create_app
        from .memory import MemoryEngine
        from .model import QwenRuntime, proposal
        from .workflow import OperationalForecast

        model = QwenRuntime(args.checkpoint, args.threads)
        app = create_app(Ledger(args.db), MemoryEngine(proposal(), model), OperationalForecast(model), token)

    lifespan = "on" if args.schema_manifest else "off"
    uvicorn.run(app, host=args.host, port=args.port, workers=1, http="h11", ws="none", lifespan=lifespan, proxy_headers=False,
                limit_concurrency=64, backlog=64, timeout_keep_alive=5, timeout_graceful_shutdown=30,
                ssl_certfile=args.ssl_certfile, ssl_keyfile=args.ssl_keyfile, server_header=False)


if __name__ == "__main__":
    main()
