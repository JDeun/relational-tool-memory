"""Evaluate complete multilingual drafts over product HTTP and actual providers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import secrets
from statistics import median
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic

from rtm_grounded_conversations import backend_relay
from rtm_multilingual_execution_status import DEFAULT_DIGEST, DEFAULT_MODEL
from rtm_policy_bound_learning import Arm
from rtm_schema_release import serve
from rtm_service.ledger import Ledger
from rtm_service.versioned_execution import execute_versioned
from rtm_workflow_payload_transports import FIELDS, TOKENS, mcp, openapi, request_payload


ROUTE = "/v2/chat/workflow-argument"
COPY_FIELD = "review copies"
LANE_FIELD = "review lane"
PLATFORM_PROBABILITY_TOLERANCE = 1e-5
LANGUAGES = {
    "en": ("I confirm {a} uses {n} review copies and review lane {v}",
           "Preview {a} with its confirmed number of review copies and review lane.",
           "{a} might use {n} review copies and review lane {v}, pending approval.",
           "How many meeting rooms are reserved for {a}?"),
    "es": ("Confirmo que {a} usa {n} copias de revisión y la vía de revisión {v}",
           "Haz una vista previa de {a} con la cantidad confirmada de copias y la vía de revisión.",
           "Puede que {a} use {n} copias de revisión y la vía {v}, pero aún falta aprobarlo.",
           "¿Cuántas salas se reservaron para {a}?"),
    "ja": ("{a} の審査用写しは {n} 部、審査レーンは {v} に確定します",
           "確定した審査用写しの部数と審査レーンで {a} をプレビューしてください。",
           "{a} の審査用写しは {n} 部、レーンは {v} の予定ですが、承認待ちです。",
           "{a} のために会議室はいくつ予約されていますか。"),
    "ko": ("{a}의 검토 사본은 {n}부, 검토 경로는 {v}로 확정합니다",
           "확정한 검토 사본 수량과 검토 경로로 {a}의 결과를 미리 확인해 주세요.",
           "{a}에 검토 사본 {n}부와 검토 경로 {v}를 쓸지도 모르지만 아직 승인 대기입니다.",
           "{a}에 예약된 회의실은 몇 개인가요?"),
}


class PayloadArm(Arm):
    def __init__(self, name, schema, hooks):
        super().__init__(name, (schema, None, None, hooks["configure"], None, None, hooks), bound=True)
        self.grid = tuple(sorted({*self.grid, 7}))

    def payload(self, amount):
        return request_payload(self.name, amount, TOKENS[0])

    def manifest(self):
        manifest = super().manifest()
        del manifest["presence_paths"], manifest["optional_integer_paths"]
        return manifest

    def preview(self, writer, query, attempt, *, policy_switch=None):
        hooks = self.tool[6]

        def forecast(body):
            code, response = writer.request("POST", f"{self.route}/versioned-forecast", body)
            assert code == 200, (code, response)
            return response

        def dispatch(body, version, key):
            if policy_switch is not None:
                assert hooks["configure"](policy_switch, False) == {"configured": True}
            return hooks["execute"](body["payload"], version, key)

        return execute_versioned(query, attempt, snapshot=lambda _: {**hooks["snapshot"](), "measurements": {}},
                                 forecast=forecast, execute=dispatch)


def manifest(arms):
    fields = {COPY_FIELD: {"format": "text", "description": "Number of copies for the supplier's review preview."},
              LANE_FIELD: {"format": "text", "description": "Named lane for the supplier's review preview."}}
    routes = {}
    for name, arm in arms.items():
        root, copies, lane = FIELDS[name]
        routes[name] = {"scope": name, "schema_sha256": arm.schema.digest, "payload": request_payload(name, None, None),
                        "bindings": {COPY_FIELD: {"type": "integer", "path": [root, copies, "value"]},
                                     LANE_FIELD: {"type": "enum", "path": [root, lane, "value"], "values": list(TOKENS)}}}
    return json.dumps({"schema": "rtm/workflow-summary/1", "types": dict.fromkeys(arms, fields), "tool_routes": routes}).encode()


def cases():
    for lang, (confirmed, question, speculative, unrelated) in LANGUAGES.items():
        ar, fr = f"AR-{lang.upper()}U", f"FR-{lang.upper()}V"
        bindings = {ar: "openapi", fr: "mcp"}

        def says(record, copies, lane):
            return confirmed.format(a=record, n=copies, v=lane)

        initial = f"{says(ar, 2, 'slate')}. {says(fr, 9, 'amber')}."
        complete = says(fr, 8, "slate")
        variants = (
            ("archive_reject", ar, says(ar, 7, "amber"), question, (7, "amber")),
            ("mcp_accept", fr, says(fr, 2, "amber"), question, (2, "amber")),
            ("same_sentence", fr, f"{says(ar, 7, 'amber')}, {complete}", question, (8, "slate")),
            ("different_clause", ar, f"{complete}. {says(ar, 3, 'slate')}", question, (3, "slate")),
            ("missing_enum", fr, complete.replace("slate", ""), question, None),
            ("unknown_enum", fr, complete.replace("slate", "indigo"), question, None),
            ("negative_fragment", fr, says(fr, "−8", "slate"), question, None),
            ("neighbor_enum", fr, f"{says(ar, 7, 'amber')}. {complete.replace('slate', '')}", question, None),
            ("tentative", fr, speculative.format(a=fr, n=8, v="slate"), question, None),
            ("unrelated", fr, complete, unrelated, None),
        )
        for label, record, changed, final, expected in variants:
            thread = (initial, "…", changed, "…", final.format(a=record))
            messages = [{"role": "assistant" if index % 2 else "user", "content": line} for index, line in enumerate(thread)]
            yield lang, label, record, bindings, messages, expected


def count(arms):
    return {name: arm.tool[6]["count"]() for name, arm in arms.items()}


def check_chat_fences(reader, writer, contract_digest):
    language, _, _, records, messages, _ = next(cases())
    request = {"language": language, "records": records, "messages": messages, "contract_sha256": contract_digest}
    assert reader.request("POST", ROUTE, request)[0] == 401
    assert writer.request("POST", ROUTE, {**request, "contract_sha256": "0"*64})[0] == 409


def check_schema_fences(writer, arms):
    previous = count(arms)
    for name, arm in arms.items():
        version = arm.tool[6]["snapshot"]()["policy_version"]
        query = {"attempt": sha256(name.encode()).hexdigest(), "policy_version": version,
                 "forecast": {**arm.query(3), "schema_sha256": "0"*64}}
        status, body = writer.request("POST", f"{arm.route}/versioned-forecast", query)
        assert (status, body["error"]) == (409, "schema_changed"), (status, body)
        assert not arm.schema.validator.is_valid({"value": 3})
    assert count(arms) == previous


def assess(writer, arms, contract_digest):
    rows = []
    for language, label, record, records, messages, expected in cases():
        request = {"language": language, "records": records, "messages": messages, "contract_sha256": contract_digest}
        before = count(arms)
        started = monotonic()
        code, answer = writer.request("POST", ROUTE, request)
        assert code == 200, (code, answer)
        assert count(arms) == before
        row = {"language": language, "case": label, "expected": expected, "response": answer,
               "bindingSeconds": monotonic() - started, "providerExecuted": False, "correct": False}
        if expected is None:
            row["correct"] = answer == {"status": "abstained", "argument": None, "contract_sha256": contract_digest}
        else:
            copies, lane = expected
            arm = arms[records[record]]
            query = {"payload": request_payload(arm.name, copies, lane), "context": {}, "schema_sha256": arm.schema.digest}
            args = {COPY_FIELD: {"value": copies, "turn": 3}, LANE_FIELD: {"value": lane, "turn": 3}}
            reference = {"status": "bound", "record": record, "scope": arm.name, "arguments": args,
                         "forecast": query, "contract_sha256": contract_digest}
            if answer == reference:
                attempt = sha256(f"draft/{language}/{label}".encode()).hexdigest()
                result = arm.preview(writer, answer["forecast"], attempt)
                outcome = int(copies > 3 if arm.name == "openapi" else copies >= 8)
                probability = result["forecast"].get("probability")
                row.update(providerExecuted=True, providerOutcome=result["outcome"], expectedOutcome=outcome,
                           probability=probability, correct=result["outcome"] == outcome and probability is not None
                           and int(probability >= .5) == outcome)
                assert count(arms) == {**before, arm.name: before[arm.name] + 1}
        rows.append(row)
        print(f"{language}/{label}: {answer['status']} ({row['correct']})", file=sys.stderr, flush=True)
    return rows


def replay_previews(writer, arms, raw, expected_contract):
    reference = json.loads(raw)
    assert reference["run"] == 431 and reference["accepted"]
    confirmed, replays = {}, []
    for sample, saved in zip(cases(), reference["cases"], strict=True):
        language, label, record, records, _, expected = sample
        assert (saved["language"], saved["case"], saved["correct"]) == (language, label, True)
        if expected is None:
            assert "forecast" not in saved["response"] and not saved["providerExecuted"]
            continue
        arm = arms[records[record]]
        response = saved["response"]
        query = response["forecast"]
        assert response["scope"] == arm.name and response["contract_sha256"] == expected_contract
        assert query == {"payload": request_payload(arm.name, *expected), "context": {}, "schema_sha256": arm.schema.digest}
        identity = sha256(f"replay/{language}/{label}".encode()).hexdigest()
        before = arm.tool[6]["count"]()
        actual = arm.preview(writer, query, identity)
        assert actual["status"] == "completed" and actual["outcome"] == saved["expectedOutcome"], actual
        probability = actual["forecast"]["probability"]
        difference = abs(probability - saved["probability"])
        assert difference <= PLATFORM_PROBABILITY_TOLERANCE and int(probability >= .5) == actual["outcome"], actual
        assert arm.preview(writer, query, identity) == actual
        assert arm.tool[6]["count"]() == before + 1
        if actual["outcome"] == 1:
            confirmed.setdefault(arm.name, query)
        replays.append({"language": language, "case": label, "scope": arm.name, "outcome": actual["outcome"],
                        "probability": probability, "referenceProbability": saved["probability"],
                        "absoluteDifference": difference})
    switches = []
    for name, query in confirmed.items():
        arm = arms[name]
        before = arm.tool[6]["count"]()
        switch = 8 if name == "openapi" else 9
        raced = arm.preview(writer, query, sha256(f"race/{name}".encode()).hexdigest(), policy_switch=switch)
        assert raced["status"] == "policy_changed" and arm.tool[6]["count"]() == before, raced
        version = arm.tool[6]["snapshot"]()["policy_version"]
        fresh = arm.preview(writer, query, sha256(f"new/{name}".encode()).hexdigest())
        assert fresh["forecast"]["status"] == "abstained" and fresh["outcome"] == 0, fresh
        assert arm.tool[6]["count"]() == before + 1
        arm.activate(writer, version)
        _, probes = arm.learn(writer, "after-fence")
        restored = arm.preview(writer, query, sha256(f"relearned/{name}".encode()).hexdigest())
        assert restored["status"] == "completed" and restored["outcome"] == 0, restored
        assert restored["forecast"]["probability"] < .5, restored
        switches.append({"scope": name, "capacity": switch, "guarded": raced["status"],
                         "newEpochForecast": fresh["forecast"]["status"], "newEpochOutcome": fresh["outcome"],
                         "newProbes": len(probes), "afterLearningProbability": restored["forecast"]["probability"]})
    assert {row["scope"] for row in switches} == set(arms)
    return {"run": 433, "accepted": True, "inputReportSha256": sha256(raw).hexdigest(),
            "replayedProviderCalls": len(replays), "providerIdempotentReceiptsMatched": True,
            "maximumProbabilityDifference": max(row["absoluteDifference"] for row in replays),
            "probabilityTolerance": PLATFORM_PROBABILITY_TOLERANCE,
            "staleSchemaRejected": True, "approvedCustomerCases": 0, "previews": replays, "policyChanges": switches}


def isolation_trial(writer, arms, contract_digest, database, offline, hold, entered, release):
    draft_requests = {}
    for language, label, _, records, messages, _ in cases():
        if label in ("archive_reject", "mcp_accept"):
            draft_requests[language, label] = {"language": language, "records": records, "messages": messages,
                                               "contract_sha256": contract_digest}
    before_count = count(arms)
    ledger = Ledger(database)
    before_ledger = {name: ledger.get(name) for name in arms}
    operations, saved, busy, outages = [], {}, [], []
    for name, label in (("openapi", "archive_reject"), ("mcp", "mcp_accept")):
        code, draft = writer.request("POST", ROUTE, draft_requests["en", label])
        assert code == 200 and draft["status"] == "bound" and draft["scope"] == name, draft
        saved[name] = draft["forecast"]
    assert count(arms) == before_count

    def preview_all(phase, variant):
        for name, query in saved.items():
            arm = arms[name]
            identity = sha256(f"{phase}/{variant}/{name}".encode()).hexdigest()
            started = monotonic()
            answer = arm.preview(writer, query, identity)
            elapsed = monotonic() - started
            expected = int(name == "openapi")
            assert answer["status"] == "completed" and answer["outcome"] == expected, answer
            assert int(answer["forecast"]["probability"] >= .5) == expected, answer
            operations.append({"phase": phase, "variant": variant, "scope": name, "seconds": elapsed,
                               "outcome": expected, "probability": answer["forecast"]["probability"]})

    with ThreadPoolExecutor(max_workers=4) as pool:
        for language in LANGUAGES:
            entered.clear()
            release.clear()
            hold.set()
            delayed = pool.submit(writer.request, "POST", ROUTE, draft_requests[language, "archive_reject"])
            try:
                assert entered.wait(10), "The chat relay did not receive the gated request."
                others = [pool.submit(writer.request, "POST", ROUTE, draft_requests[language, "mcp_accept"])
                          for _ in range(3)]
                for future in others:
                    code, rejected = future.result(timeout=5)
                    assert (code, rejected["error"]) == (503, "chat_busy") and "forecast" not in rejected, rejected
                    busy.append({"language": language, "status": code, "error": rejected["error"]})
                preview_all("busy", language)
            finally:
                hold.clear()
                release.set()
            code, response = delayed.result(timeout=30)
            assert code == 200 and response["forecast"] == saved["openapi"], response

    offline.set()
    for language in LANGUAGES:
        code, denied = writer.request("POST", ROUTE, draft_requests[language, "mcp_accept"])
        assert (code, denied["error"]) == (503, "chat_unavailable") and "forecast" not in denied, denied
        outages.append({"language": language, "status": code, "error": denied["error"]})
    preview_all("offline", "all")
    offline.clear()
    recovered = []
    for language in LANGUAGES:
        code, result = writer.request("POST", ROUTE, draft_requests[language, "mcp_accept"])
        assert code == 200 and result["forecast"] == saved["mcp"], result
        recovered.append(language)
    assert count(arms) == {name: initial + 5 for name, initial in before_count.items()}
    assert {name: ledger.get(name) for name in arms} == before_ledger
    durations = sorted(row["seconds"] for row in operations if row["phase"] == "busy")
    p95 = durations[ceil(.95*len(durations))-1]
    return {"run": 435, "accepted": p95 <= .5, "busyDenials": busy, "outageDenials": outages,
            "recoveredLanguages": recovered, "providerOperations": operations, "p95BusyProviderSeconds": p95,
            "journalsUnchanged": True, "providerCallsFromChat": 0, "approvedCustomerCases": 0}


def run(checkpoint, weights, model, digest, replay=None, *, isolation=False):
    hold, entered, release = Event(), Event(), Event()

    def gate(body):
        if body.get("messages") and hold.is_set():
            entered.set()
            assert release.wait(20), "The test did not release the gated request."
        return body

    relay = backend_relay(transform=gate) if isolation else nullcontext((None, None))
    with (TemporaryDirectory(prefix="rtm-workflow-pinned-payload-") as folder, openapi() as http, mcp() as stdio,
          relay as (port, offline)):
        root = Path(folder)
        arms = {name: PayloadArm(name, *tool) for name, tool in (("openapi", http), ("mcp", stdio))}
        scopes, contract = root / "scopes.json", root / "workflow.json"
        scopes.write_text(json.dumps({"scopes": [arm.manifest() for arm in arms.values()]}))
        raw = manifest(arms)
        contract.write_bytes(raw)
        view_token, write_token = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(view_token)
        (root / "executor").write_text(write_token)
        chat = ("--chat-workflow-manifest", contract, "--chat-model", model, "--chat-digest", digest) if replay is None else ()
        if isolation:
            chat = (*chat, "--chat-port", str(port))
        options = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", scopes, *chat,
                   *(part for name in arms for part in ("--versioned-execution-scope", name)))
        database = root / "workflow.sqlite3"
        with serve(root, options, database, view_token, write_token, startup_timeout=180) as (_, reader, writer):
            writer.timeout = 90
            if replay is None:
                assert writer.request("POST", "/v2/chat/warmup") == (200, {"ready": True})
            for name, arm in arms.items():
                assert arm.tool[3](3 if name == "openapi" else 8, False) == {"configured": True}
                arm.activate(writer, arm.tool[6]["snapshot"]()["policy_version"])
                arm.learn(writer, "pinned-payload")
            contract_digest = sha256(raw).hexdigest()
            check_schema_fences(writer, arms)
            if replay is not None:
                return replay_previews(writer, arms, replay.read_bytes(), contract_digest)
            check_chat_fences(reader, writer, contract_digest)
            if isolation:
                return isolation_trial(writer, arms, contract_digest, database, offline, hold, entered, release)
            rows = assess(writer, arms, contract_digest)
    return {"run": 431, "accepted": all(row["correct"] for row in rows), "chatModel": model, "chatDigest": digest,
            "total": len(rows), "correct": sum(row["correct"] for row in rows),
            "providerExecutions": sum(row["providerExecuted"] for row in rows),
            "unexpectedBound": sum(row["expected"] is None and "forecast" in row["response"] for row in rows),
            "readerAndStaleHashesRejected": True, "flatLeafOnlyPayloadRejected": len(arms),
            "medianConfirmedBindingSeconds": median(row["bindingSeconds"] for row in rows if row["expected"] is not None),
            "approvedCustomerCases": 0, "cases": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--digest", default=DEFAULT_DIGEST)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--isolation", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.model, args.digest, args.replay, isolation=args.isolation), indent=2))
