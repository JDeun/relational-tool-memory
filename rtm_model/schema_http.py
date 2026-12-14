"""Authenticated HTTP entry point for pre-registered read-only schema forecasts."""

from collections import Counter
from contextlib import asynccontextmanager
import re
from threading import Lock

from jsonschema import ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
from starlette.routing import Route

from rtm_service.api import Access, body, failure
from rtm_service.ledger import ServiceError
from rtm_service.memory import identifier, shape, require


def schema_app(cases, token, *, prewarm=True):
    if not isinstance(token, bytes) or not re.fullmatch(rb"[A-Za-z0-9._~-]{32,256}", token):
        raise ValueError("Expected a 32 to 256 character service token.")
    cases = dict(cases)
    for name, (schema, memory) in cases.items():
        identifier(name)
        if schema.digest != memory.schema_digest:
            raise ValueError("The registered schema does not match the memory.")

    async def forecast(request):
        name = identifier(request.path_params["scope"])
        if name not in cases:
            raise ServiceError(404, "unknown_scope", "No matching schema memory.")
        schema, memory = cases[name]
        query = await body(request)
        shape(query, ("payload", "context", "schema_sha256"))
        require(isinstance(query["context"], dict), "Expected an object of pre-execution measurements.")
        if query["schema_sha256"] != schema.digest:
            raise ServiceError(409, "schema_changed", "The registered declaration hash has changed.")

        def read():
            try:
                point = schema.measure(query["payload"], context=query["context"])
            except ValidationError as exc:
                raise ServiceError(422, "schema_violation", "Tool arguments did not match the registered declaration.") from exc
            revision, probability = memory.forecast_measurement(point)
            if probability is None:
                return {"status": "abstained", "revision": revision}
            return {"status": "predicted", "revision": revision, "probability": probability}

        return JSONResponse(await run_in_threadpool(read))

    async def error(_, exception):
        return failure(exception)

    @asynccontextmanager
    async def ready(_app):
        if prewarm:
            for _, memory in cases.values():
                await run_in_threadpool(memory.prewarm)
        yield

    app = Starlette(routes=[Route("/v2/schema-memories/{scope}/forecast", forecast, methods=["POST"])],
                    exception_handlers={ServiceError: error}, lifespan=ready)
    return Access(app, token, Counter(), Lock())
