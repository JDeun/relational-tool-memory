"""Check the HTTP evidence ledger against physical same-version provider drift."""

import argparse
import asyncio
import csv
import json
import sqlite3
from contextlib import closing
from functools import partial
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from typing import Literal

import httpx
import rtm_grouped_memory_training as grouped
import rtm_signed_stage_cause_diagnostic as signed
from pydantic import BaseModel, ConfigDict, Field
from rtm_matched_route_revalidation import persistent_http_tool
from test_schema_journal import FakeReader

from rtm_model.schema_http import schema_app
from rtm_model.schema_journal import SchemaJournal
from rtm_model.schema_manifest import instrument_catalog
from rtm_model.schema_memory import SchemaRTM
from rtm_model.tool_schema import ToolSchema
from rtm_service.adaptive_measurement import (
    ROUTE_CHALLENGES,
    collect_adaptive_measurement,
)
from rtm_service.ledger import Ledger
from rtm_service.versioned_execution import (
    ToolProtocolError,
    request_identity,
    stage_signature_payload,
)

RUN = 610
NAMESPACE = "rtm/610/physical-policy-instance"
VERSION = "stable-provider-version"
ENDPOINT = "/v1/instance-diagnostic"
SCOPES = ("openapi", "mcp")
PAYLOADS = ({"profile": "site-a", "bad": 1}, {"profile": "site-b", "bad": 1})


class Request(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    action: Literal["observe", "advance", "witness", "common", "lane-0", "lane-1", "lane-2", "lane-3"]
    point: int = Field(ge=0, le=1)
    binding: str = Field(pattern=r"^[a-f0-9]{64}$")


API = {"openapi": "3.1.0", "info": {"title": "Volatile parser diagnostic", "version": "1"},
       "paths": {ENDPOINT: {"post": {"requestBody": {"content": {"application/json": {
           "schema": Request.model_json_schema()}}}}}}}


def projection(name):
    return {"stage": name, "projection": "after"}


def diagnostic(action, point):
    return {"payload": {"action": action, "point": point}, "context": {}}


def instance_state(database, scope, point, *, advance):
    with closing(sqlite3.connect(database, timeout=5)) as provider, provider:
        if advance:
            provider.execute("UPDATE parser_instances SET generation=generation+1 WHERE scope=? AND point=?", (scope, point))
        value, = provider.execute("SELECT generation FROM parser_instances WHERE scope=? AND point=?", (scope, point)).fetchone()
        return value


def native_outcome(scope, strict):
    if scope == "mcp":
        try:
            b"report-\xc3(".decode("utf-8", errors="strict" if strict else "replace")
        except UnicodeDecodeError:
            return 1
    else:
        try:
            next(csv.reader(['report,"unclosed'], strict=strict))
        except csv.Error:
            return 1
    return 0


def provider(database, scope, *, action, point, binding):
    generation = instance_state(database, scope, point, advance=action == "advance")
    if action == "advance":
        return {"generation": generation, "policy_version": VERSION}
    route = generation % 4
    if action == "witness":
        state = {"high": route >> 1, "low": route & 1, "current": 1, "confirmed": 1}
    else:
        rejected = native_outcome(scope, bool(point ^ (generation % 2)))
        if action == "observe":
            return {"rejected": rejected}
        state = {"route": route & 1, "parser": rejected}
    digest = request_identity(**diagnostic(action, point))
    instance = sha256(f"{scope}/{point}/{generation}".encode()).hexdigest()
    attempt = sha256(f"{NAMESPACE}/{binding}/{digest}/{instance}".encode()).hexdigest()
    packet = {"point": point, "policy_instance_sha256": instance, "executed_steps": list(state),
              "executed_transitions": [[step, before, after] for step, before, after in
                                       zip(state, [0, *list(state.values())[:-1]], state.values(), strict=True)],
              "receipt": {"attempt": attempt, "scope": scope, "request_sha256": digest, "policy_version": VERSION,
                          "outcome": 0, "status": "completed"}}
    packet["signature"] = signed.signer(scope, NAMESPACE).sign(stage_signature_payload(packet, binding)).hex()
    return packet


def configure(scope, schema):
    stage = {"points": [diagnostic("witness", i) for i in range(2)], "atomic": True,
             "signing_public_key": signed.signer(scope, NAMESPACE).public_key().public_bytes_raw().hex(),
             "channels": {"route": projection("route"), "parser": projection("parser")},
             "adaptive_route": {"route_bits": [projection("high"), projection("low")], "current": projection("current"),
                                "witness": projection("confirmed"), "require_same_policy_instance": True,
                                "challenge_points": [[diagnostic(action, point) for action in ROUTE_CHALLENGES] for point in range(2)]}}
    catalog = instrument_catalog({"purpose": "validate the route", "channels": {"route": "route", "parser": "parser status"},
                                  "stage_diagnostics": stage}, schema=schema, point_count=2)
    return SchemaRTM(FakeReader(), schema.digest, [schema.measure(payload, context={}) for payload in PAYLOADS],
                     scope=scope, instrumentation=catalog, bind_policy_version=True, require_versioned_measurements=True)


async def exercise(database, clients, release):
    schema = ToolSchema({"type": "object"})
    cases = {scope: (schema, configure(scope, schema)) for scope in SCOPES}
    reader, executor = (token_hex(20) for _ in range(2))
    auth = {"Authorization": f"Bearer {executor}"}
    journal = SchemaJournal(Ledger(database), cases)

    def app(ledger):
        return schema_app(cases, reader.encode(), executor_token=executor.encode(), journal=ledger, prewarm=False,
                          versioned_scopes=SCOPES)

    def url(scope, endpoint):
        return f"/v2/schema-memories/{scope}/{endpoint}"

    async def event(client, scope, event_id, revision, kind, status=201, **fields):
        body = {"event_id": event_id, "expected_revision": revision, "source": "fixture", "schema_sha256": schema.digest,
                "type": kind, "policy_version": VERSION, **fields}
        response = await client.post(url(scope, "events"), headers=auth, json=body)
        assert response.status_code == status, response.json()
        return response.json()

    async def ticket(client, scope):
        response = await client.get(url(scope, "instrument-plan"), headers=auth)
        assert response.status_code == 200 and response.json()["plan"]["adaptive_route"]["require_same_policy_instance"] is True
        return response.json()

    async def forecast(client, scope, state):
        measurements = state[1]["measured"]
        results = []
        for point, payload in enumerate(PAYLOADS):
            query = {"attempt": f"{point:064x}", "policy_version": VERSION,
                     "forecast": {"schema_sha256": schema.digest, "payload": payload, "context": {},
                                  "measurements": {name: values[point] for name, values in measurements.items()}}}
            response = await client.post(url(scope, "versioned-forecast"), headers=auth, json=query)
            assert response.status_code == 200, response.json()
            results.append(response.json())
        return results

    def read(scope, action, point, binding="0" * 64):
        return clients[scope]({"action": action, "point": point, "binding": binding})

    async def collect(client, scope, *, race=False):
        current = await ticket(client, scope)
        calls = {}

        def gather(action, point, binding):
            if race and point == 1 and action != "witness":
                assert read(scope, "advance", point)["policy_version"] == VERSION
            reading = read(scope, action, point, binding)
            calls.setdefault(point, {})["witness" if action == "witness" else "challenge"] = reading
            return reading

        try:
            result = collect_adaptive_measurement(current, scope=scope, read=gather)
        except ToolProtocolError as exc:
            assert race and "policy instance confirmed by the witness" in str(exc)
            assert all(len(pair) == 2 for pair in calls.values())
            result = {"instrument": current["plan"]["instrument"], "plan_sha256": current["plan"]["plan_sha256"],
                      "adaptive_readings": list(calls.values())}
        else:
            assert not race and result.pop("status") == "completed" and result.pop("policy_version") == VERSION
        return current["revision"], result

    output = {}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app(journal)), base_url="http://rtm.local") as client:
        for scope in SCOPES:
            await event(client, scope, "activate", 0, "policy_epoch")
            for point in range(2):
                await event(client, scope, f"seed-{point}", point + 1, "observe", point=point,
                            rejected=read(scope, "observe", point)["rejected"])
            number, batch = await collect(client, scope)
            await event(client, scope, "initial-diagnostic", number, "measure", **batch)
        for changed, steady in (SCOPES, SCOPES[::-1]):
            unaffected = journal.ledger.get(steady)
            control = await forecast(client, steady, unaffected)
            await event(client, changed, "withdraw", 4, "unmeasure", instrument="route")
            before = journal.ledger.get(changed)
            number, batch = await collect(client, changed, race=True)
            rejected = await event(client, changed, "mixed-diagnostic", number, "measure", status=409, **batch)
            assert rejected["error"] == "stage_receipt_conflict" and journal.ledger.get(changed) == before
            pairs = batch["adaptive_readings"]
            equal = [pair["witness"]["policy_instance_sha256"] == pair["challenge"]["policy_instance_sha256"] for pair in pairs]
            assert equal == [True, False]
            assert read(changed, "advance", 1)["generation"] == 2
            number, batch = await collect(client, changed)
            await event(client, changed, "recovered-diagnostic", number, "measure", **batch)
            assert journal.ledger.get(steady) == unaffected and await forecast(client, steady, unaffected) == control
            fresh = journal.ledger.get(changed)
            predicted = await forecast(client, changed, fresh)
            assert all(value["status"] == "predicted" for value in predicted), predicted
            output[changed] = {"instanceEqualityDuringChange": equal, "httpConflict": rejected["error"],
                               "unaffectedScopeMatched": True, "revision": fresh[0], "forecasts": predicted}
    opened = SchemaJournal(Ledger(database), cases, create=False)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app(opened)), base_url="http://rtm.local") as client:
        for scope in SCOPES:
            assert await forecast(client, scope, opened.ledger.get(scope)) == output[scope]["forecasts"]
    return {"run": RUN, "release": release, "scopeAudits": opened.audit(), "scopeResults": output}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--provider-db", type=Path)
    parser.add_argument("--release")
    args = parser.parse_args()
    if args.stdio:
        grouped.stdio(partial(provider, args.provider_db, "mcp"), name="Version-stable fixture provider", structured=True,
                      payload_model=Request)
        return
    with TemporaryDirectory(prefix="rtm-physical-policy-") as folder:
        root = Path(folder)
        database = root / "provider.sqlite3"
        with closing(sqlite3.connect(database)) as store, store:
            store.execute("CREATE TABLE parser_instances(scope TEXT, point INTEGER, generation INTEGER, PRIMARY KEY(scope,point))")
            store.executemany("INSERT INTO parser_instances VALUES (?, ?, 0)", ((scope, point) for scope in SCOPES for point in range(2)))
        with (persistent_http_tool(publication=API, endpoint=ENDPOINT, provider=partial(provider, database, "openapi")) as http,
              grouped.mcp_tool(__file__, arguments=("--provider-db", str(database)), structured=True) as mcp):
            report = asyncio.run(exercise(root / "journal.sqlite3", {"openapi": http, "mcp": mcp}, args.release))
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
