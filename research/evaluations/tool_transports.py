from contextlib import contextmanager
from functools import partial
from http.client import HTTPConnection
import os
from pathlib import Path
import sys
from tempfile import TemporaryFile
from threading import Thread
from typing import Literal

from anyio.from_thread import start_blocking_portal
from flask import Flask
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.mcpserver import MCPServer
from werkzeug.serving import WSGIRequestHandler, make_server
from werkzeug.wrappers import Request, Response


class QuietHandler(WSGIRequestHandler):
    def log(self, *_args):
        pass


def api_request(guarded, stale, marker):
    route = "conditional" if guarded else "unconditional"
    tag = f'"revision-{marker}"'
    return f"/{route}/{marker}", {"If-Match": '"previous"' if stale else tag}, tag


def inspect_etag(raw):
    _, headers, tag = raw
    return int(headers["If-Match"] != tag)


@contextmanager
def http_api():
    @Request.application
    def serve(request):
        response = Response("saved document metadata")
        response.set_etag(f"revision-{request.path.rsplit('/', 1)[-1]}")
        if request.path.startswith("/conditional/"):
            response.make_conditional(request)
        return response

    with make_server("127.0.0.1", 0, serve, request_handler=QuietHandler) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()

        def call(raw):
            route, headers, _ = raw
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                connection.request("GET", route, headers=headers)
                response = connection.getresponse()
                response.read()
                assert response.status in (200, 412), response.status
                return int(response.status == 412)
            finally:
                connection.close()

        try:
            yield call
        finally:
            server.shutdown()
            worker.join()


def priority_request(strict, invalid, marker):
    return ("strict_preview" if strict else "loose_preview",
            {"reference": f"report-{marker}", "priority": "urgent" if invalid else "normal"})


def inspect_priority(raw):
    _, arguments = raw
    return int(arguments["priority"] not in ("normal", "bulk"))


def serve_mcp():
    server = MCPServer("RTM read-only scheduling preview fixture")

    @server.tool()
    def strict_preview(reference: str, priority: Literal["normal", "bulk"]) -> str:
        return f"{reference} would be queued with priority {priority}"

    @server.tool()
    def loose_preview(reference: str, priority: str) -> str:
        return f"{reference} would be queued with priority {priority}"

    server.run(transport="stdio")


@contextmanager
def mcp_stdio():
    parameters = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).resolve())],
                                       env={"PYTHONPATH": os.environ.get("PYTHONPATH", ""), "PYTHONDONTWRITEBYTECODE": "1"})
    with TemporaryFile(mode="w+") as server_log, start_blocking_portal() as portal:
        client = Client(stdio_client(parameters, errlog=server_log))
        with portal.wrap_async_context_manager(client):
            catalog = portal.call(client.list_tools)
            assert {tool.name for tool in catalog.tools} == {"strict_preview", "loose_preview"}

            def call(raw):
                name, arguments = raw
                result = portal.call(partial(client.call_tool, name, arguments=arguments))
                return int(result.is_error)

            yield call, client.protocol_version


def flask_request(numeric_route, nonnumeric, marker):
    route = "number" if numeric_route else "any"
    raw_id = f"draft-{marker}" if nonnumeric else str(int.from_bytes(marker.encode(), "big"))
    return f"/{route}/{raw_id}"


def inspect_route(path):
    return int(not path.rsplit("/", 1)[-1].isdecimal())


@contextmanager
def flask_wsgi():
    app = Flask(__name__)

    @app.get("/number/<int:report_id>")
    @app.get("/any/<report_id>")
    def report(report_id):
        return {"report": report_id}

    with app.test_client() as client:
        def call(path):
            response = client.get(path)
            assert response.status_code in (200, 404), response.status_code
            return int(response.status_code == 404)

        yield call


if __name__ == "__main__":
    serve_mcp()
