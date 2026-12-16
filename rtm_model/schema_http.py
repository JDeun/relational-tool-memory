"""Authenticated HTTP entry point for pre-registered read-only schema forecasts."""

from collections import Counter
from contextlib import asynccontextmanager, nullcontext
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
from rtm_service.execution_summary import MESSAGES as EXECUTION_LANGUAGES, execution_summary, forecast_summary
from rtm_service.ledger import ServiceError
from rtm_service.memory import identifier, shape, require
from rtm_service.shadow import FALLBACK_COMPARISON, FALLBACK_COMPARISONS
from rtm_service.versioned_execution import valid_attempt, valid_version

from .decimal_measurement import DecimalMeasurementError
from .schema_relation import request_identity


def schema_app(cases, token, *, prewarm=True, journal=None, executor_token=None, chat_backend=None,
               workflow_contract=None, shadow=None, shadow_tokens=(), versioned_scopes=()):
    if not isinstance(token, bytes) or not re.fullmatch(rb"[A-Za-z0-9._~-]{32,256}", token):
        raise ValueError("Expected a 32 to 256 character service token.")
    if journal is not None and (not isinstance(executor_token, bytes) or executor_token == token
                                or not re.fullmatch(rb"[A-Za-z0-9._~-]{32,256}", executor_token)):
        raise ValueError("Durable evidence requires a separate executor token.")
    if workflow_contract is not None and chat_backend is None:
        raise ValueError("A workflow contract requires the local chat backend.")
    cases = dict(cases)
    versioned_scopes = frozenset(versioned_scopes)
    if versioned_scopes and (journal is None or not versioned_scopes <= cases.keys()):
        raise ValueError("Versioned forecasting requires approved journal scopes.")
    bound_scopes = {name for name, (_, memory) in cases.items() if memory.bind_policy_version}
    paired_scopes = {name for name, (_, memory) in cases.items() if memory.paired_revision is not None}
    if not bound_scopes <= versioned_scopes:
        raise ValueError("Policy-bound evidence requires an approved versioned journal scope.")
    if workflow_contract is not None and any(route["scope"] not in bound_scopes
                                             for route in workflow_contract.tool_routes.values()):
        raise ValueError("Workflow tool routes require approved policy-bound scopes.")
    if workflow_contract is not None and any("schema_sha256" in route
                                             and route["schema_sha256"] != cases[route["scope"]][0].digest
                                             for route in workflow_contract.tool_routes.values()):
        raise ValueError("A pinned workflow tool schema hash does not match its registered scope.")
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
        if shadow.comparison and not shadow.external_reference and any(
                cases[name][1].hypothesis_slots is None for name in shadow.scopes):
            raise ValueError("Paired shadow capture requires a hypothesis prior in every capture scope.")
        if shadow.versioned and not shadow.scopes <= versioned_scopes:
            raise ValueError("A policy-version capture requires approved versioned execution scopes.")
        if not shadow.versioned and bound_scopes & shadow.scopes:
            raise ValueError("Policy-bound evidence requires a policy-version capture.")
        if not shadow.receipt_required and any(cases[name][1].require_execution_receipts for name in shadow.scopes):
            raise ValueError("Execution-receipt scopes require a receipt-bound capture.")
        if shadow.learned_comparison:
            if not shadow.scopes <= bound_scopes or any(not cases[name][1].learned_memory_comparison for name in shadow.scopes):
                raise ValueError("Learned capture requires approved policy-bound learned comparison scopes.")
            shadow.bind_learned_memories({name: cases[name][1].snapshot() for name in shadow.scopes})
    elif shadow_tokens:
        raise ValueError("Shadow credentials require capture storage.")

    def named_scope(value):
        name = identifier(value)
        if name not in cases:
            raise ServiceError(404, "unknown_scope", "No matching schema memory.")
        return name

    def scope(request):
        return named_scope(request.path_params["scope"])

    async def read_forecast(name, query, *, hypothesis=False, comparison=None, policy_version=None, learned_compare=False):
        schema, memory = cases[name]
        require(isinstance(query, dict), "Expected a forecast object.")
        fields = ("payload", "context", "schema_sha256")
        shape(query, (*fields, "measurements") if "measurements" in query else fields)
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
            if learned_compare:
                identity = request_identity(query["payload"], query["context"])
                revision, learned, reference = journal.memory_comparison(
                    name, point, instruments, identity, policy_version=policy_version)
                return {"revision": revision, "learned": learned or {"status": "abstained"},
                        "reference": reference or {"status": "abstained"}}
            if comparison:
                identity = request_identity(query["payload"], query["context"])
                revision, candidate, reference = journal.paired_forecast(
                    name, point, instruments, identity, fallback_only=comparison in FALLBACK_COMPARISONS,
                    policy_version=policy_version)
                return {"revision": revision, "status": candidate["status"] if candidate is not None else "abstained",
                        "probability": candidate["probability"] if candidate is not None else None,
                        "reference_probability": reference}
            if hypothesis:
                identity = request_identity(query["payload"], query["context"])
                revision, result = journal.hypothesis_forecast(name, point, instruments, identity,
                                                               policy_version=policy_version)
                return {"revision": revision, **(result or {"status": "abstained"})}
            if journal is None:
                revision, probability = memory.forecast_measurement(point, instruments)
            else:
                revision, probability = journal.forecast(name, point, instruments, policy_version=policy_version)
            if probability is None:
                return {"status": "abstained", "revision": revision}
            return {"status": "predicted", "revision": revision, "probability": probability}

        return await run_in_threadpool(read)

    async def forecast(request):
        name = scope(request)
        return JSONResponse(await read_forecast(name, await body(request, exact_decimals=cases[name][0].accepts_decimals)))

    async def hypothesis_forecast(request):
        name = scope(request)
        query = await body(request, exact_decimals=cases[name][0].accepts_decimals)
        version = None
        if name in bound_scopes and isinstance(query, dict) and "policy_version" in query:
            version = query.pop("policy_version")
            require(valid_version(version), "Expected an opaque tool policy version.")
        return JSONResponse(await read_forecast(name, query, hypothesis=True, policy_version=version))

    def versioned_decision(attempt, policy_version, revision, status, probability):
        decision = {"attempt": attempt, "policy_version": policy_version, "revision": revision,
                    "status": "predicted" if status == "structural" else status}
        if status != "abstained":
            decision["probability"] = probability
        return decision

    def validate_versioned(query):
        shape(query, ("attempt", "policy_version", "forecast"))
        require(valid_attempt(query["attempt"]) and valid_version(query["policy_version"]),
                "Expected an attempt ID and an opaque tool policy version.")

    async def read_versioned(name, query):
        comparison = FALLBACK_COMPARISON if cases[name][1].hypothesis_slots is not None else None
        result = await read_forecast(name, query["forecast"], comparison=comparison, policy_version=query["policy_version"])
        return versioned_decision(query["attempt"], query["policy_version"], result["revision"],
                                  result["status"], result.get("probability"))

    async def versioned_forecast(request):
        name = scope(request)
        if name not in versioned_scopes:
            raise ServiceError(404, "versioned_forecast_unavailable", "This scope has no approved versioned forecast.")
        query = await body(request, exact_decimals=cases[name][0].accepts_decimals)
        validate_versioned(query)
        return JSONResponse(await read_versioned(name, query))

    async def learned_memory_comparison(request):
        name = scope(request)
        schema, memory = cases[name]
        if not memory.learned_memory_comparison:
            raise ServiceError(404, "comparison_unavailable", "This scope has no approved learned memory comparison.")
        query = await body(request, exact_decimals=schema.accepts_decimals)
        validate_versioned(query)
        result = await read_forecast(name, query["forecast"], learned_compare=True, policy_version=query["policy_version"])
        return JSONResponse({"attempt": query["attempt"], "policy_version": query["policy_version"], **result})

    def revision_plan(request):
        name = scope(request)
        if name not in paired_scopes:
            raise ServiceError(404, "revision_comparison_unavailable", "This scope has no approved paired revision comparison.")
        contract = cases[name][1].paired_revision
        return JSONResponse({"plan_sha256": contract.plan, "profiles": contract.profiles})

    async def revision_comparison(request):
        name = scope(request)
        if name not in paired_scopes:
            raise ServiceError(404, "revision_comparison_unavailable", "This scope has no approved paired revision comparison.")
        schema = cases[name][0]
        query = await body(request, exact_decimals=schema.accepts_decimals)
        shape(query, ("attempt", "policy_version", "forecast", "instance", "source", "current"))
        require(valid_attempt(query["attempt"]) and valid_attempt(query["instance"]) and valid_version(query["policy_version"]),
                "Expected an attempt, a policy instance, and an opaque policy version.")
        identifier(query["source"])
        forecast = query["forecast"]
        shape(forecast, ("payload", "context", "schema_sha256"))
        require(isinstance(forecast["context"], dict), "Expected an object of pre-execution measurements.")
        if forecast["schema_sha256"] != schema.digest:
            raise ServiceError(409, "schema_changed", "The registered declaration hash has changed.")
        try:
            schema.measure(forecast["payload"], context=forecast["context"])
        except ValidationError as exc:
            raise ServiceError(422, "schema_violation", "Tool arguments did not match the registered declaration.") from exc
        except DecimalMeasurementError as exc:
            raise ServiceError(422, "invalid_measurement", str(exc)) from exc
        identity = request_identity(forecast["payload"], forecast["context"])
        revision, probabilities = await run_in_threadpool(journal.revision_comparison, name, query, identity)
        return JSONResponse({"attempt": query["attempt"], "policy_version": query["policy_version"], "revision": revision,
                             "status": "predicted" if probabilities is not None else "abstained", "probabilities": probabilities})

    async def shadow_forecast(request):
        name = scope(request)
        exact = cases[name][0].accepts_decimals
        attempt = await body(request, exact_decimals=exact)
        event_id, recorded = await run_in_threadpool(lambda: shadow.reserve(name, attempt, exact_decimals=exact))
        if recorded is None:
            try:
                comparison = None if shadow.external_reference else shadow.comparison
                result = await read_forecast(name, attempt["forecast"], comparison=comparison,
                                             learned_compare=shadow.learned_comparison,
                                             policy_version=attempt.get("policy_version"))
                if shadow.learned_comparison:
                    result = {**result["learned"], "revision": result["revision"],
                              "reference_probability": result["reference"].get("probability"),
                              "reference_status": result["reference"]["status"]}
            except ServiceError:
                result = None
            except BaseException:
                with CancelScope(shield=True):
                    await run_in_threadpool(shadow.finish, event_id, None)
                raise
            with CancelScope(shield=True):
                recorded = await run_in_threadpool(shadow.finish, event_id, result)
        if shadow.versioned and recorded["status"] != "error":
            if shadow.learned_comparison:
                status = recorded["pair"]["reference_status"]
                probability = recorded["reference_probability"]
            else:
                status = recorded["pair"]["candidate_status"]
                probability = recorded["probability"]
            recorded["decision"] = versioned_decision(attempt["event"], attempt["policy_version"], recorded["revision"],
                                                       status, probability)
        return JSONResponse(recorded)

    async def shadow_outcome(request):
        name, observation = scope(request), await body(request)
        accepted = await run_in_threadpool(shadow.outcome, name, observation)
        return JSONResponse({"replayed": not accepted}, status_code=201 if accepted else 200)

    async def shadow_dispatch(request):
        name, grant = scope(request), await body(request)
        accepted = await run_in_threadpool(shadow.grant_dispatch, name, grant)
        return JSONResponse({"granted": accepted}, status_code=201 if accepted else 200)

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

    async def read_workflow(request):
        query = await body(request)
        shape(query, ("messages", "contract_sha256", "language", "records"))
        return workflow_contract.request(query["contract_sha256"], query["language"], query["records"], history(query["messages"]))

    async def workflow_summary(request):
        workflow = await read_workflow(request)
        answer = await chat_backend.workflow_summary(workflow)
        return JSONResponse({**answer, "contract_sha256": workflow_contract.digest})

    async def workflow_argument(request):
        workflow = await read_workflow(request)
        record = workflow.explicit_target()
        route = workflow_contract.tool_routes.get(workflow.records.get(record))
        withheld = {"status": "abstained", "argument": None, "contract_sha256": workflow_contract.digest}
        if route is None:
            return JSONResponse(withheld)
        name = route["scope"]
        if "bindings" in route:
            candidate = workflow.payload_candidate(record, route)
            if candidate is None:
                return JSONResponse(withheld)
            payload, arguments = candidate
            schema = cases[name][0]
            try:
                await run_in_threadpool(schema.measure, payload, context={})
            except (ValidationError, DecimalMeasurementError):
                return JSONResponse(withheld)
            if not await chat_backend.confirms_workflow_payload(workflow, record, arguments):
                return JSONResponse(withheld)
            return JSONResponse({"status": "bound", "record": record, "scope": name, "arguments": arguments,
                                 "forecast": {"payload": payload, "context": {}, "schema_sha256": schema.digest},
                                 "contract_sha256": workflow_contract.digest})
        argument = workflow.integer_candidate(record)
        if argument is None or not await chat_backend.confirms_workflow_argument(workflow, record, route["field"], argument):
            return JSONResponse(withheld)
        return JSONResponse({"status": "bound", "record": record, "scope": name, "field": route["field"],
                             "schema_sha256": cases[name][0].digest, "argument": argument,
                             "contract_sha256": workflow_contract.digest})

    async def summarize_execution(request):
        query = await body(request)
        shape(query, ("scope", "attempt", "language", "messages"))
        language = query["language"]
        require(isinstance(language, str) and language in EXECUTION_LANGUAGES, "Unsupported execution explanation language.")
        name = named_scope(query["scope"])
        messages = history(query["messages"])
        evidence = await run_in_threadpool(shadow.execution_view, name, query["attempt"])
        intent = await chat_backend.execution_intent(messages)
        if intent in ("execution", "outcome", "forecast"):
            # Follow updates received while the conversation model selected an intent.
            evidence = await run_in_threadpool(shadow.execution_view, name, query["attempt"])
        return JSONResponse(execution_summary(language, intent, evidence))

    async def summarize_forecast(request):
        query = await body(request, exact_decimals=has_decimal_scope)
        shape(query, ("scope", "snapshot", "language", "messages"))
        language = query["language"]
        require(isinstance(language, str) and language in EXECUTION_LANGUAGES, "Unsupported forecast explanation language.")
        name = named_scope(query["scope"])
        if name not in bound_scopes:
            raise ServiceError(404, "versioned_chat_unavailable", "This scope does not bind forecasts to learned policy versions.")
        snapshot = query["snapshot"]
        validate_versioned(snapshot)
        if has_decimal_scope and not cases[name][0].accepts_decimals and contains_decimal(snapshot["forecast"]):
            raise ServiceError(400, "invalid_json", "Invalid JSON request.")
        intent = await chat_backend.execution_intent(history(query["messages"]))
        decision = await read_versioned(name, snapshot) if intent == "current_forecast" else None
        return JSONResponse(forecast_summary(language, decision))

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

    async def execution_outcome(request):
        name, query = scope(request), await body(request)
        shape(query, ("point", "policy_version"))
        require(type(query["point"]) is int and query["point"] >= 0 and valid_version(query["policy_version"]),
                "Expected an approved point and an opaque tool policy version.")
        value = await run_in_threadpool(journal.execution_outcome, name, query["point"], query["policy_version"])
        return JSONResponse(value)

    @asynccontextmanager
    async def ready(_app):
        if prewarm:
            if journal is not None:
                await run_in_threadpool(journal.prewarm)
            else:
                for _, memory in cases.values():
                    await run_in_threadpool(memory.prewarm)
        with shadow.service_lifetime() if shadow is not None else nullcontext():
            yield

    prefix = "/v2/schema-memories/{scope}"
    routes = [Route("/healthz", health), Route("/readyz", ready_state), Route("/metrics", metrics),
              Route(prefix + "/forecast", forecast, methods=["POST"])]
    if journal is not None:
        routes.extend((Route(prefix + "/probe", probe), Route(prefix + "/instrument-plan", instrument_plan),
                       Route(prefix + "/temporal-plan", temporal_plan),
                       Route(prefix + "/hypothesis-forecast", hypothesis_forecast, methods=["POST"]),
                       Route(prefix + "/execution-outcome", execution_outcome, methods=["POST"]),
                       Route(prefix + "/events", events, methods=["POST"])))
    if versioned_scopes:
        routes.append(Route(prefix + "/versioned-forecast", versioned_forecast, methods=["POST"]))
        routes.append(Route(prefix + "/learned-memory-comparison", learned_memory_comparison, methods=["POST"]))
    if paired_scopes:
        routes.extend((Route(prefix + "/revision-evidence-plan", revision_plan),
                       Route(prefix + "/revision-memory-comparison", revision_comparison, methods=["POST"])))
    if chat_backend is not None:
        routes.extend((Route("/v2/chat", chat, methods=["POST"]), Route("/v2/chat/ready", chat_ready),
                       Route("/v2/chat/verified-summary", verified_summary, methods=["POST"]),
                       Route("/v2/chat/warmup", chat_warmup, methods=["POST"])))
        if shadow is not None and shadow.dispatch_required:
            routes.append(Route("/v2/chat/tool-execution", summarize_execution, methods=["POST"]))
        if bound_scopes:
            routes.append(Route("/v2/chat/versioned-forecast", summarize_forecast, methods=["POST"]))
    if workflow_contract is not None:
        routes.append(Route("/v2/chat/workflow-summary", workflow_summary, methods=["POST"]))
        if workflow_contract.tool_routes:
            routes.append(Route("/v2/chat/workflow-argument", workflow_argument, methods=["POST"]))
    role_routes = ()
    if shadow is not None:
        routes.extend((Route(prefix + "/shadow-forecast", shadow_forecast, methods=["POST"]),
                       Route(prefix + "/shadow-outcome", shadow_outcome, methods=["POST"])))
        role_routes = tuple(zip(("/shadow-forecast", "/shadow-outcome"), shadow_tokens, strict=True))
        if shadow.dispatch_required:
            routes.append(Route(prefix + "/shadow-dispatch", shadow_dispatch, methods=["POST"]))
    app = Starlette(routes=routes, exception_handlers={ServiceError: error}, lifespan=ready)
    return Access(app, token, counters, lock, executor_token=executor_token, route_tokens=role_routes)
