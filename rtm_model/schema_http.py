"""Authenticated HTTP entry point for pre-registered read-only schema forecasts."""

from collections import Counter
from contextlib import asynccontextmanager
import re
from threading import Lock

from anyio import CancelScope
from jsonschema import ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from rtm_service.api import Access, body, failure
from rtm_service.chat import grounded_history, history
from rtm_service.decimal_json import contains_decimal
from rtm_service.ledger import ServiceError
from rtm_service.memory import identifier, shape, require
from rtm_service.shadow import FALLBACK_COMPARISON

from .decimal_measurement import DecimalMeasurementError
from .schema_relation import request_identity


def schema_app(cases, token, *, prewarm=True, journal=None, executor_token=None, chat_backend=None,
               workflow_contract=None, shadow=None, shadow_tokens=(), hypothesis_fallback_scopes=()):
    if not isinstance(token, bytes) or not re.fullmatch(rb"[A-Za-z0-9._~-]{32,256}", token):
        raise ValueError("Expected a 32 to 256 character service token.")
    if journal is not None and (not isinstance(executor_token, bytes) or executor_token == token
                                or not re.fullmatch(rb"[A-Za-z0-9._~-]{32,256}", executor_token)):
        raise ValueError("Durable evidence requires a separate executor token.")
    if workflow_contract is not None and chat_backend is None:
        raise ValueError("A workflow contract requires the local chat backend.")
    cases = dict(cases)
    fallback_scopes = frozenset(hypothesis_fallback_scopes)
    if fallback_scopes and (journal is None or not fallback_scopes <= cases.keys()
                            or any(cases[name][1].hypothesis_slots is None for name in fallback_scopes)):
        raise ValueError("Hypothesis fallback requires registered journal scopes with an approved hypothesis prior.")
    has_decimal_scope = any(schema.accepts_decimals for schema, _ in cases.values())
    counters, lock = Counter(), Lock()
    for name, (schema, memory) in cases.items():
        identifier(name)
        if schema.digest != memory.schema_digest:
            raise ValueError("The registered schema does not match the memory.")
    if shadow is not None:
        if (journal is None or not shadow.scopes <= cases.keys() or len(shadow_tokens) != 2
                or any(not isinstance(role, bytes) or not re.fullmatch(rb"[A-Za-z0-9._~-]{32,256}", role)
                       for role in shadow_tokens)
                or len({token, executor_token, *shadow_tokens}) != 4):
            raise ValueError("Shadow capture requires approved schema scopes and distinct credentials.")
        if shadow.comparison and any(cases[name][1].hypothesis_slots is None for name in shadow.scopes):
            raise ValueError("Paired shadow capture requires a hypothesis prior in every capture scope.")
    elif shadow_tokens:
        raise ValueError("Shadow credentials require capture storage.")

    def named_scope(value):
        name = identifier(value)
        if name not in cases:
            raise ServiceError(404, "unknown_scope", "No matching schema memory.")
        return name

    def scope(request):
        return named_scope(request.path_params["scope"])

    async def read_forecast(name, query, *, hypothesis=False, comparison=None, require_receipt=False, issue_receipt=False):
        schema, memory = cases[name]
        require(isinstance(query, dict), "Expected a forecast object.")
        fields = ("payload", "context", "schema_sha256")
        if "measurements" in query:
            fields = (*fields, "measurements")
        if require_receipt and "instrument_receipt" in query:
            fields = (*fields, "instrument_receipt")
        shape(query, fields)
        require(isinstance(query["context"], dict), "Expected an object of pre-execution measurements.")
        instruments = query.get("measurements", {})
        require(isinstance(instruments, dict) and len(instruments) <= 8, "Expected an object of read-only measurements.")
        for name_key, number in instruments.items():
            identifier(name_key)
            require(type(number) is int and abs(number) <= 2**53 - 1, "Expected an integer instrument measurement.")
        if query["schema_sha256"] != schema.digest:
            raise ServiceError(409, "schema_changed", "The registered declaration hash has changed.")

        def read():
            try:
                point = schema.measure(query["payload"], context=query["context"])
            except ValidationError as exc:
                raise ServiceError(422, "schema_violation", "Tool arguments did not match the registered declaration.") from exc
            except DecimalMeasurementError as exc:
                raise ServiceError(422, "invalid_measurement", str(exc)) from exc
            if issue_receipt:
                identity = request_identity(query["payload"], query["context"])
                return journal.issue_instrument_receipt(name, identity, instruments)
            if comparison:
                identity = request_identity(query["payload"], query["context"])
                revision, candidate, reference = journal.paired_forecast(
                    name, point, instruments, identity, fallback_only=comparison == FALLBACK_COMPARISON,
                    receipt=query.get("instrument_receipt"), require_receipt=require_receipt)
                return {"revision": revision, "status": candidate["status"] if candidate is not None else "abstained",
                        "probability": candidate["probability"] if candidate is not None else None,
                        "reference_probability": reference}
            if hypothesis:
                identity = request_identity(query["payload"], query["context"])
                revision, result = journal.hypothesis_forecast(name, point, instruments, identity)
                return {"revision": revision, **(result or {"status": "abstained"})}
            if journal is None:
                revision, probability = memory.forecast_measurement(point, instruments)
            else:
                revision, probability = journal.forecast(name, point, instruments)
            if probability is None:
                return {"status": "abstained", "revision": revision}
            return {"status": "predicted", "revision": revision, "probability": probability}

        return await run_in_threadpool(read)

    async def forecast(request):
        name = scope(request)
        query = await body(request, exact_decimals=cases[name][0].accepts_decimals)
        if name not in fallback_scopes:
            return JSONResponse(await read_forecast(name, query))
        result = await read_forecast(name, query, comparison=FALLBACK_COMPARISON, require_receipt=True)
        if result["status"] == "abstained":
            return JSONResponse({"status": "abstained", "revision": result["revision"]})
        status = "predicted" if result["status"] == "structural" else result["status"]
        return JSONResponse({"status": status, "revision": result["revision"], "probability": result["probability"]})

    async def hypothesis_forecast(request):
        name = scope(request)
        query = await body(request, exact_decimals=cases[name][0].accepts_decimals)
        return JSONResponse(await read_forecast(name, query, hypothesis=True))

    async def instrument_receipt(request):
        name = scope(request)
        if name not in fallback_scopes:
            raise ServiceError(404, "instrument_receipt_unavailable", "This scope has no enabled forecast fallback.")
        query = await body(request, exact_decimals=cases[name][0].accepts_decimals)
        return JSONResponse(await read_forecast(name, query, issue_receipt=True))

    async def shadow_forecast(request):
        name = scope(request)
        exact = cases[name][0].accepts_decimals
        attempt = await body(request, exact_decimals=exact)
        event_id, recorded = await run_in_threadpool(lambda: shadow.reserve(name, attempt, exact_decimals=exact))
        if recorded is not None:
            return JSONResponse(recorded)
        try:
            result = await read_forecast(name, attempt["forecast"], comparison=shadow.comparison)
        except ServiceError:
            result = None
        except BaseException:
            with CancelScope(shield=True):
                await run_in_threadpool(shadow.finish, event_id, None)
            raise
        with CancelScope(shield=True):
            recorded = await run_in_threadpool(shadow.finish, event_id, result)
        return JSONResponse(recorded)

    async def shadow_outcome(request):
        name, observation = scope(request), await body(request)
        accepted = await run_in_threadpool(shadow.outcome, name, observation)
        return JSONResponse({"replayed": not accepted}, status_code=201 if accepted else 200)

    async def chat(request):
        query = await body(request, exact_decimals=has_decimal_scope)
        require(isinstance(query, dict), "Expected a conversation object.")
        shape(query, ("messages", "tool_context") if "tool_context" in query else ("messages",))
        messages = history(query["messages"])
        result = None
        if "tool_context" in query:
            linked = query["tool_context"]
            shape(linked, ("scope", "forecast"))
            name = named_scope(linked["scope"])
            if has_decimal_scope and not cases[name][0].accepts_decimals and contains_decimal(linked["forecast"]):
                raise ServiceError(400, "invalid_json", "Invalid JSON request.")
            result = await read_forecast(name, linked["forecast"])
            if result["status"] == "abstained":
                return JSONResponse({"status": "abstained", "forecast": result, "content": None})
            messages = grounded_history(messages, result)
        answer = await chat_backend.complete(messages)
        return JSONResponse({"status": "completed", "forecast": result, **answer})

    async def chat_ready(_request):
        value = await chat_backend.ready()
        return JSONResponse({"ready": value}, status_code=200 if value else 503)

    async def verified_summary(request):
        query = await body(request)
        shape(query, ("messages",))
        answer = await chat_backend.verified_summary(history(query["messages"]))
        return JSONResponse({**answer, "forecast": None})

    async def workflow_summary(request):
        query = await body(request)
        shape(query, ("messages", "contract_sha256", "language", "records"))
        workflow = workflow_contract.request(query["contract_sha256"], query["language"], query["records"], history(query["messages"]))
        answer = await chat_backend.workflow_summary(workflow)
        return JSONResponse({**answer, "contract_sha256": workflow_contract.digest})

    async def chat_warmup(_request):
        await chat_backend.warmup()
        return JSONResponse({"ready": True})

    async def error(_, exception):
        return failure(exception)

    async def health(_request):
        return JSONResponse({"status": "ok"})

    def ready_state(_request):
        value = journal is None or journal.ledger.ready()
        return JSONResponse({"ready": value}, status_code=200 if value else 503)

    def metrics(_request):
        with lock:
            samples = sorted(counters.items())
        values = [f'rtm_http_responses_total{{status="{status}"}} {count}' for status, count in samples]
        return PlainTextResponse("\n".join(["# TYPE rtm_http_responses_total counter", *values, ""]),
                                 media_type="text/plain; version=0.0.4")

    def probe(request):
        return JSONResponse(journal.plan(scope(request)))

    def instrument_plan(request):
        return JSONResponse(journal.measurement_plan(scope(request)))

    def temporal_plan(request):
        return JSONResponse(journal.temporal_plan(scope(request)))

    async def events(request):
        name, event = scope(request), await body(request)
        revision, committed = await run_in_threadpool(journal.append, name, event)
        return JSONResponse({"revision": revision, "replayed": not committed}, status_code=201 if committed else 200)

    @asynccontextmanager
    async def ready(_app):
        if prewarm:
            if journal is not None:
                await run_in_threadpool(journal.prewarm)
            else:
                for _, memory in cases.values():
                    await run_in_threadpool(memory.prewarm)
        yield

    prefix = "/v2/schema-memories/{scope}"
    routes = [Route("/healthz", health), Route("/readyz", ready_state), Route("/metrics", metrics),
              Route(prefix + "/forecast", forecast, methods=["POST"])]
    if journal is not None:
        routes.extend((Route(prefix + "/probe", probe), Route(prefix + "/instrument-plan", instrument_plan),
                       Route(prefix + "/temporal-plan", temporal_plan),
                       Route(prefix + "/hypothesis-forecast", hypothesis_forecast, methods=["POST"]),
                       Route(prefix + "/events", events, methods=["POST"])))
    if fallback_scopes:
        routes.append(Route(prefix + "/instrument-receipt", instrument_receipt, methods=["POST"]))
    if chat_backend is not None:
        routes.extend((Route("/v2/chat", chat, methods=["POST"]), Route("/v2/chat/ready", chat_ready),
                       Route("/v2/chat/verified-summary", verified_summary, methods=["POST"]),
                       Route("/v2/chat/warmup", chat_warmup, methods=["POST"])))
    if workflow_contract is not None:
        routes.append(Route("/v2/chat/workflow-summary", workflow_summary, methods=["POST"]))
    role_routes = ()
    if shadow is not None:
        routes.extend((Route(prefix + "/shadow-forecast", shadow_forecast, methods=["POST"]),
                       Route(prefix + "/shadow-outcome", shadow_outcome, methods=["POST"])))
        role_routes = tuple(zip(("/shadow-forecast", "/shadow-outcome"), shadow_tokens, strict=True))
    app = Starlette(routes=routes, exception_handlers={ServiceError: error}, lifespan=ready)
    return Access(app, token, counters, lock, executor_token=executor_token, route_tokens=role_routes)
