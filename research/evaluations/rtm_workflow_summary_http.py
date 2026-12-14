"""Replay the cited-summary integration gate on the actual durable service CLI."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

from rtm_model.tool_schema import ToolSchema
from rtm_service.ledger import Ledger

from rtm_cross_host_schema_recovery import create_tokens
from rtm_grounded_conversations import backend_relay, prepare
from rtm_multilingual_revision_context import normalized
from rtm_named_summary_fields import truth
from rtm_schema_release import API, append, event, serve
from rtm_summary_mixed_contracts import summarize
from rtm_summary_new_contracts import SCHEMAS, holdout
from structured_causal_discovery import DIGEST, MODEL


ROUTE = "/v2/chat/workflow-summary"


def exercise(read, write, schema, database, digest, in_citation, release, arm, cohort):
    rows = []
    forecast_path = f"{API}/sqlite-cap/forecast"
    forecast_query = {"schema_sha256": schema.digest, "payload": 6, "context": {}}
    with closing(sqlite3.connect(":memory:")) as db:
        for point, amount in enumerate((1, 3, 4, 6)):
            rejected, = db.execute("SELECT ? > 3", (amount,)).fetchone()
            append(write, "sqlite-cap", event(schema, f"tool-{point}", point, "observe", point=point, rejected=rejected))
    before = Ledger(database).get("sqlite-cap")
    forecast = read.request("POST", forecast_path, forecast_query)
    assert forecast[0] == 200 and forecast[1]["status"] == "predicted" and forecast[1]["probability"] > .5
    for language, ambiguous, sample, plan, kinds in cohort():
        name, payload, required, forbidden = sample
        query = {**payload, "contract_sha256": digest, "language": language, "records": kinds}
        started = perf_counter()
        code, reply = read.request("POST", ROUTE, query)
        seconds = perf_counter()-started
        assert code == 200 and reply["contract_sha256"] == digest, reply
        expected = truth(required, plan)
        fields = reply["fields"]
        if fields is None:
            assert reply == {"status": "abstained", "fields": None, "reason": "unverified_workflow_summary", "contract_sha256": digest}
            values = None
        else:
            assert reply["status"] == "completed" and reply["model"] == MODEL and reply["model_digest"] == DIGEST
            values = {record: {field: entry["value"] for field, entry in selected.items()} for record, selected in fields.items()}
            for selected in fields.values():
                for entry in selected.values():
                    source = payload["messages"][entry["turn"]-1]
                    assert source["role"] == "user" and entry["value"] in source["content"]
        leaked = [value for value in forbidden if any(normalized(value) in normalized(text)
                                                        for selected in (values or {}).values() for text in selected.values())]
        passed = (values is None if ambiguous else values == expected) and not leaked
        rows.append({"case": name, "language": language, "ambiguous": ambiguous, "result": {
            "passed": passed, "leaks": leaked, "seconds": seconds, "response": reply, "expected": expected}})
        print(name, passed, f"{seconds:.2f}s", file=sys.stderr, flush=True)

    language, _, sample, _, kinds = next(cohort())
    request = {**sample[1], "contract_sha256": digest, "language": language, "records": kinds}
    assert read.request("POST", ROUTE, request, auth=False)[0] == 401
    assert write.request("POST", ROUTE, request)[0] == 401
    assert read.request("POST", ROUTE, {**request, "contract_sha256": "0" * 64})[0] == 409
    assert read.request("POST", ROUTE, {**request, "records": dict.fromkeys(kinds, "unknown")})[0] == 422
    assert read.request("POST", ROUTE, {**request, "tool_context": forecast_query})[0] == 422
    arm.set()
    with ThreadPoolExecutor(max_workers=1) as calls:
        handling = calls.submit(read.request, "POST", ROUTE, request)
        try:
            assert in_citation.wait(40), "Citation stage was not reached."
            busy, response = read.request("POST", "/v2/chat", {"messages": [{"role": "user", "content": "Say ready."}]})
            assert busy == 503 and response["error"] == "chat_busy"
            assert read.request("POST", forecast_path, forecast_query) == forecast
        finally:
            release.set()
        assert handling.result() == (200, rows[0]["result"]["response"])
    assert Ledger(database).get("sqlite-cap") == before
    return rows, request, forecast, forecast_query, before


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--run", type=int, choices=(329, 335, 338, 340), default=329)
    args = parser.parse_args()
    if args.run == 340:
        from rtm_workflow_summary_rollback_holdout import TYPES as types, extended_holdout as cohort
    elif args.run == 338:
        from rtm_workflow_summary_rollback_holdout import TYPES as types, holdout as cohort
    elif args.run == 335:
        from rtm_workflow_summary_release_holdout import TYPES as types, holdout as cohort
    else:
        types, cohort = SCHEMAS, holdout
    schema = ToolSchema({"type": "integer"})
    in_citation, release, arm = Event(), Event(), Event()

    def gate(payload):
        if arm.is_set() and payload["messages"][0]["content"].startswith("For each selected record field"):
            in_citation.set()
            assert release.wait(12), "Busy check did not release the relay."
        return payload

    with TemporaryDirectory(prefix="rtm-workflow-http-") as folder, backend_relay(transform=gate) as (port, offline):
        directory = Path(folder)
        manifest, registered, database = (directory / name for name in ("schema.json", "workflow.json", "evidence.sqlite3"))
        manifest.write_text(json.dumps({"scopes": [{"name": "sqlite-cap", "schema": schema.document, "compound": False,
                                                   "points": [{"payload": n, "context": {}} for n in (1, 3, 4, 6)]}]}))
        contract = {"schema": "rtm/workflow-summary/1", "types": {
            kind: {field: {"format": mode, "description": meaning} for field, (mode, meaning) in fields.items()}
            for kind, fields in types.items()}}
        raw = json.dumps(contract).encode()
        registered.write_bytes(raw)
        digest = sha256(raw).hexdigest()
        keys = create_tokens(directory)
        common = ("--checkpoint", args.checkpoint, "--schema-manifest", manifest, "--memory-weights", args.weights,
                  "--chat-model", MODEL, "--chat-digest", DIGEST, "--chat-port", str(port), "--chat-workflow-manifest", registered)
        with serve(directory, common, database, *keys, startup_timeout=120) as (_, read, write):
            read.timeout = 50
            prep = prepare(read, write)
            rows, request, forecast, forecast_query, before = exercise(read, write, schema, database, digest, in_citation, release, arm, cohort)
            offline.set()
            assert read.request("POST", ROUTE, request)[0] == 503
            assert read.request("GET", "/v2/chat/ready") == (503, {"ready": False})
            assert read.request("POST", f"{API}/sqlite-cap/forecast", forecast_query) == forecast
            assert Ledger(database).get("sqlite-cap") == before
        offline.clear()
        arm.clear()
        with serve(directory, common, database, *keys, startup_timeout=120) as (_, read, _):
            read.timeout = 50
            assert read.request("POST", f"{API}/sqlite-cap/forecast", forecast_query) == forecast
            assert read.request("POST", ROUTE, request) == (200, rows[0]["result"]["response"])
            assert Ledger(database).get("sqlite-cap") == before
    report = summarize(rows, "result")
    ambiguous = sum(row["ambiguous"] for row in rows)
    keep = (report["correct"] >= 11 and min(report["by_language"].values()) >= 2
            and report["leaks"] == 0 and report["withheld"] == ambiguous and report["p95_seconds"] <= 25)
    print(json.dumps({"run": args.run, "decision": "keep" if keep else "discard", "report": report, "preparation": prep,
                      "contract_sha256": digest, "model_digest": DIGEST, "controls": {"outage_isolated": True,
                      "model_slot_held_between_calls": True, "restart_replayed": True, "ledger_unchanged": True,
                      "malformed_or_unauthorized_refused": 5}, "rows": rows, "approved_customer_cases": 0}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
