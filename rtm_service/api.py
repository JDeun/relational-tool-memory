from collections import Counter
from decimal import Decimal, InvalidOperation
from hmac import compare_digest
import json
from threading import Lock

from anyio import fail_after
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from . import VERSION
from .ledger import ServiceError
from .memory import event_payload, identifier, manifest, require, shape, text


MAX_BODY = 512 * 1024


def failure(error):
    headers = {"Retry-After": "1"} if error.status == 503 else {}
    return JSONResponse({"error": error.code, "message": error.message}, status_code=error.status, headers=headers)


class Access:
    def __init__(self, app, token, counters, lock, *, executor_token=None, route_tokens=()):
        self.app, self.token, self.counters, self.lock = app, token, counters, lock
        self.executor_token = executor_token
        self.route_tokens = route_tokens

    async def __call__(self, scope, receive, send):
        async def count(message):
            if message["type"] == "http.response.start":
                with self.lock:
                    self.counters[message["status"]] += 1
                message.setdefault("headers", []).extend(((b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff")))
            await send(message)

        if scope["type"] == "http" and scope["path"] not in ("/healthz", "/readyz"):
            credentials = [value for name, value in scope["headers"] if name == b"authorization"]
            scheme, _, value = credentials[0].partition(b" ") if len(credentials) == 1 else (b"", b"", b"")
            expected = self.token
            if self.executor_token is not None and (
                scope["path"].endswith(("/probe", "/instrument-plan", "/temporal-plan", "/events", "/hypothesis-forecast",
                                        "/versioned-forecast", "/execution-outcome", "/shadow-dispatch", "/learned-memory-comparison",
                                        "/revision-evidence-plan", "/revision-memory-comparison"))
                or scope["path"] in ("/v2/chat/warmup", "/v2/chat/workflow-argument")
            ):
                expected = self.executor_token
            for suffix, route_token in self.route_tokens:
                if scope["path"].endswith(suffix):
                    expected = route_token
                    break
            if scheme.lower() != b"bearer" or not compare_digest(expected, value):
                response = JSONResponse({"error": "unauthorized"}, status_code=401, headers={"WWW-Authenticate": "Bearer"})
                return await response(scope, receive, count)
        await self.app(scope, receive, count)


def unique_fields(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate fields")
    return value


async def body(request, *, exact_decimals=False):
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise ServiceError(415, "invalid_media_type", "Expected application/json.")
    payload = bytearray()
    try:
        with fail_after(10):
            async for chunk in request.stream():
                if len(payload) + len(chunk) > MAX_BODY:
                    raise ServiceError(413, "payload_too_large", "Request exceeds the JSON body limit.")
                payload.extend(chunk)
    except TimeoutError as exc:
        raise ServiceError(408, "request_timeout", "Request body timed out.") from exc
    except ClientDisconnect as exc:
        raise ServiceError(400, "disconnected", "Request was interrupted.") from exc

    def reject_constant(_):
        raise ValueError("nonfinite JSON")

    try:
        return json.loads(payload.decode("utf-8"), object_pairs_hook=unique_fields, parse_constant=reject_constant,
                          parse_float=Decimal if exact_decimals else reject_constant)
    except (ValueError, InvalidOperation, UnicodeError, RecursionError) as exc:
        raise ServiceError(400, "invalid_json", "Invalid JSON request.") from exc


def ledger_page(value, default, minimum, maximum):
    if value is None:
        return default
    require(value.isascii() and value.isdigit() and len(value) <= 19, "Invalid page parameter.")
    parsed = int(value)
    require(minimum <= parsed <= maximum, "Page parameter outside supported bounds.")
    return parsed


def create_app(ledger, engine, operations, token):
    counters, lock = Counter(), Lock()

    async def health(_):
        return JSONResponse({"status": "ok", "version": VERSION})

    def ready(_):
        return JSONResponse({"ready": True}) if ledger.ready() else JSONResponse({"ready": False}, status_code=503)

    def metrics(_):
        with lock:
            values = sorted(counters.items())
        lines = ["# TYPE rtm_http_responses_total counter"]
        lines.extend(f'rtm_http_responses_total{{status="{status}"}} {value}' for status, value in values)
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    def scope(request):
        return identifier(request.path_params["scope"])

    async def create(request):
        name = scope(request)
        fields, probe_fields = manifest(await body(request))
        revision, created = await run_in_threadpool(ledger.create, name, fields, probe_fields)
        return JSONResponse({"memory": name, "revision": revision}, status_code=201 if created else 200)

    def state(request):
        revision, stored = ledger.get(scope(request))
        return JSONResponse({"revision": revision, **engine.describe(stored)})

    async def append(request):
        name = scope(request)
        payload = event_payload(await body(request))
        revision, committed = await run_in_threadpool(ledger.append, name, payload, engine.apply)
        return JSONResponse({"revision": revision, "replayed": not committed}, status_code=201 if committed else 200)

    def history(request):
        after = ledger_page(request.query_params.get("after"), 0, 0, 2**63-1)
        limit = ledger_page(request.query_params.get("limit"), 50, 1, 100)
        return JSONResponse({"events": ledger.history(scope(request), after, limit)})

    def plan(request):
        revision, state = ledger.get(scope(request))
        return JSONResponse({"revision": revision, "probe": engine.plan(engine.reconstruct(state), state)})

    async def forecast(request):
        name, value = scope(request), await body(request)
        shape(value, ("values",))

        def read():
            revision, state = ledger.get(name)
            return {"revision": revision, **engine.forecast(state, value["values"])}

        return JSONResponse(await run_in_threadpool(read))

    async def instruments(request):
        name, value = scope(request), await body(request)
        shape(value, ("purpose", "instruments"))
        purpose, choices = text(value["purpose"]), value["instruments"]
        require(isinstance(choices, list) and 2 <= len(choices) <= 8, "Expected 2 to 8 read-only instruments.")
        keys, descriptions = [], []
        for candidate in choices:
            shape(candidate, ("id", "description"))
            keys.append(identifier(candidate["id"]))
            descriptions.append(text(candidate["description"]))
        require(len(set(keys)) == len(keys), "Instrument IDs must be unique.")

        def rank():
            revision, _ = ledger.get(name)
            return {"revision": revision, "ranked_instruments": [keys[i] for i in engine.model.instruments(purpose, descriptions)]}

        return JSONResponse(await run_in_threadpool(rank))

    async def runtime(request):
        value = await body(request)
        return JSONResponse(await run_in_threadpool(operations, value))

    async def error(_, exc):
        return failure(exc)

    prefix = "/v1/memories/{scope}"
    app = Starlette(routes=[Route("/healthz", health), Route("/readyz", ready), Route("/metrics", metrics),
                            Route(prefix, create, methods=["PUT"]), Route(prefix, state),
                            Route(prefix + "/events", append, methods=["POST"]), Route(prefix + "/events", history),
                            Route(prefix + "/probe", plan), Route(prefix + "/forecast", forecast, methods=["POST"]),
                            Route(prefix + "/instruments", instruments, methods=["POST"]),
                            Route("/v1/operations/forecast", runtime, methods=["POST"])],
                    exception_handlers={ServiceError: error})
    return Access(app, token, counters, lock)
