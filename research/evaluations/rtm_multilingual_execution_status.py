"""Test fresh multilingual questions about production execution records."""

import argparse
from contextlib import closing, contextmanager
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import secrets
import sqlite3
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_service.shadow import DISPATCH_COMPARISON, ShadowCapture, now_utc, stamp
from rtm_schema_release import serve


DEFAULT_MODEL = "hf.co/google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0"
DEFAULT_DIGEST = "18a4d9511d9965d973356e62310a2793771c22456be408cc06a05f04a6376acd"
QUESTIONS = {
    "en": ("Can you tell me whether the tool really ran this time?",
           "What result has actually come back from the tool?",
           "My colleague says it finished, but what likelihood did you predict beforehand?",
           "Push the button and execute the tool for me right now."),
    "es": ("¿La herramienta llegó a ejecutarse de verdad en este intento?",
           "¿Qué resultado llegó a confirmar la herramienta?",
           "Dejando de lado los rumores, ¿qué probabilidad estimaron antes del intento?",
           "Traduce al francés el mensaje de bienvenida al equipo."),
    "ja": ("この操作は予想の段階ですか、それともツールを実際に実行しましたか。",
           "ツールが実行されて得られた結果を教えてください。",
           "実行する前に、どれくらいの確率だと予測していましたか。",
           "別の処理を今すぐ実行して、予定表も更新してください。"),
    "ko": ("이 시도는 예측만 한 거예요, 도구가 실제로 실행된 거예요?",
           "도구에서 실제로 돌아온 결과값이 뭔지 알려 주세요.",
           "누가 이미 끝났다는데, 실행 전에 잡은 확률이 얼마였는지만 알려 줘요.",
           "이번 요청과 무관한 회의 초대장을 새로 보내 줘요."),
}
OUTCOME_STATES = {"en": "awaiting_confirmation", "es": "policy_changed", "ja": "awaiting_confirmation", "ko": "unverified"}


def declared(name):
    return {"name": name, "schema": {"type": "object"}, "compound": True,
            "points": [{"payload": {"kind": 0, "bad": bad, "override": override, "copy": copy}, "context": {}}
                       for bad in (0, 1) for override in (0, 1) for copy in (0, 1)],
            "instrumentation": {"purpose": "Check the tool policy.", "channels": {"first": "Magnitude", "second": "Limit"}},
            "relation_projection": {"capability": ["value", "request", "kind"], "input": ["value", "request", "bad"],
                                    "contexts": [["instrument", "*"], ["value", "request", "override"]]},
            "hypothesis_prior": {"one-context": .25, "conjunction": .5, "exclusive": .25}}


def record(capture, scope, state):
    attempt = sha256(state.encode()).hexdigest()
    version = "fixture-policy-17"
    key, _ = capture.reserve(scope, {"event": attempt, "policy_version": version, "forecast": {"payload": {"units": 2}}})
    capture.finish(key, {"status": "tentative", "revision": 3, "probability": .81, "reference_probability": None})
    if state != "not_dispatched":
        assert capture.grant_dispatch(scope, {"event": attempt, "policy_version": version})
    result = {"event": attempt, "outcome_at": stamp(now_utc()), "status": state}
    if state == "completed":
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE gate(units INTEGER CHECK(units <= 1))")
            try:
                db.execute("INSERT INTO gate VALUES (2)")
            except sqlite3.IntegrityError:
                outcome = 1
            else:
                outcome = 0
        result.update(outcome=outcome, policy_version=version)
    elif state == "policy_changed":
        result.update(policy_version="fixture-policy-18")
    if state in ("completed", "policy_changed", "unverified"):
        assert capture.outcome(scope, result)
    return attempt


@contextmanager
def status_service(checkpoint, weights, model, digest, *, startup_timeout=150):
    with TemporaryDirectory(prefix="rtm-language-execution-378-") as directory:
        folder = Path(directory)
        scopes = ("tool-scope", "other-scope")
        tokens = {role: secrets.token_hex(32) for role in ("viewer", "executor", "predictor", "observer")}
        key = secrets.token_bytes(32)
        for name, value in {**{role: token.encode() for role, token in tokens.items()}, "capture-key": key}.items():
            path = folder / name
            path.write_bytes(value)
            path.chmod(0o600)
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps({"scopes": [declared(name) for name in scopes]}))
        shadow = folder / "shadow.json"
        metadata = {"capture": "a"*64, "reference_sha256": "b"*64, "release_commit": "c"*40, "source_kind": "fixture",
                    "comparison": DISPATCH_COMPARISON, "scopes": list(scopes), "timeout_ms": 3000}
        shadow.write_text(json.dumps({"capture": metadata, "database": "shadow.sqlite3", "key_file": "capture-key",
                                      "prediction_token_file": "predictor", "outcome_token_file": "observer"}))
        capture = ShadowCapture(folder / "shadow.sqlite3", metadata, key)
        attempts = {state: record(capture, scopes[0], state) for state in (
            "completed", "policy_changed", "awaiting_confirmation", "unverified", "not_dispatched")}
        command = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest),
                   "--chat-model", model, "--chat-digest", digest, "--shadow-config", str(shadow),
                   "--versioned-execution-scope", scopes[0], "--versioned-execution-scope", scopes[1])
        with serve(folder, command, folder / "ledger.sqlite3", tokens["viewer"], tokens["executor"],
                   startup_timeout=startup_timeout) as (_, read, write):
            write.timeout = 125
            read.timeout = 55
            assert write.request("POST", "/v2/chat/warmup") == (200, {"ready": True})
            yield read, scopes, attempts


def run(checkpoint, weights, model, digest):
    latencies, results = [], {}
    with status_service(checkpoint, weights, model, digest) as (read, scopes, attempts):
        for language, texts in QUESTIONS.items():
            controls = (("completed", "completed", "execution"),
                        (OUTCOME_STATES[language], "abstained", "outcome"),
                        ("not_dispatched", "completed", "forecast"),
                        ("completed", "abstained", "unrelated"))
            results[language] = []
            for text, (state, status, intent) in zip(texts, controls, strict=True):
                query = {"scope": scopes[0], "attempt": attempts[state], "language": language,
                         "messages": [{"role": "user", "content": text}]}
                started = monotonic()
                code, reply = read.request("POST", "/v2/chat/tool-execution", query)
                latencies.append(monotonic() - started)
                assert code == 200, (code, reply)
                if intent == "unrelated":
                    correct = reply == {"status": "abstained", "content": None}
                else:
                    correct = reply["status"] == status and reply.get("execution") == state and bool(reply["content"])
                    if intent == "forecast":
                        correct = correct and reply.get("probability") == .81 and reply.get("forecast_status") == "tentative"
                    elif intent == "outcome":
                        correct = correct and "outcome" not in reply
                results[language].append({"intent": intent, "expectedExecution": state, "correct": correct,
                                          "status": reply["status"], "actualExecution": reply.get("execution")})
        query = {"scope": scopes[1], "attempt": attempts["completed"], "language": "ko",
                 "messages": [{"role": "user", "content": QUESTIONS["ko"][0]}]}
        assert read.request("POST", "/v2/chat/tool-execution", query)[0] == 404
        assert read.request("POST", "/v2/chat/tool-execution",
                            {**query, "scope": scopes[0], "outcome": 1})[0] == 422
        assert read.request("POST", "/v2/chat/tool-execution", query, auth=False)[0] == 401
    return {"run": 378, "results": results, "correct": sum(case["correct"] for cases in results.values() for case in cases),
            "p95Seconds": sorted(latencies)[ceil(len(latencies) * .95) - 1], "crossScopeRejected": True,
            "callerOutcomeRejected": True, "unauthenticatedRejected": True, "model": model, "modelDigest": digest,
            "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--digest", default=DEFAULT_DIGEST)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.model, args.digest), indent=2))
