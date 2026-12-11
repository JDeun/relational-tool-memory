import argparse
import json
from pathlib import Path
import re

from . import VERSION
from .ledger import Ledger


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
    backup = commands.add_parser("backup")
    backup.add_argument("--db", type=Path, required=True)
    backup.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--db", type=Path, required=True)
    args = parser.parse_args()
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

    token = args.token_file.read_bytes().strip()
    if not re.fullmatch(rb"[A-Za-z0-9._~-]{32,256}", token):
        parser.error("token-file must contain one 32 to 256 character service token")
    if not (1 <= args.port <= 65535 and 1 <= args.threads <= 32):
        parser.error("port or thread count is outside the supported range")
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        parser.error("configure both TLS certificate and key")

    import uvicorn

    from .api import create_app
    from .memory import MemoryEngine
    from .model import QwenRuntime, proposal
    from .workflow import OperationalForecast

    model = QwenRuntime(args.checkpoint, args.threads)
    app = create_app(Ledger(args.db), MemoryEngine(proposal(), model), OperationalForecast(model), token)
    uvicorn.run(app, host=args.host, port=args.port, workers=1, http="h11", ws="none", lifespan="off", proxy_headers=False,
                limit_concurrency=64, backlog=64, timeout_keep_alive=5, timeout_graceful_shutdown=30,
                ssl_certfile=args.ssl_certfile, ssl_keyfile=args.ssl_keyfile, server_header=False)


if __name__ == "__main__":
    main()
