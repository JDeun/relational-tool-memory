"""Replay a pinned public multilingual sample and actual SQLite forecasts through RTM."""

import argparse
from collections import Counter
from contextlib import closing, contextmanager, nullcontext
from hashlib import sha256
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import ceil
from pathlib import Path
import re
import secrets
import signal
import sqlite3
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, perf_counter

from rtm_model.tool_schema import ToolSchema
from rtm_service.chat import CONTEXT_TOKENS, REPLY_TOKENS
from rtm_service.ledger import Ledger
from rtm_schema_release import API, append, event, new_port, serve
from structured_causal_discovery import DIGEST, MODEL, api, check_model


SAMPLE = 24
REVISION = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
FILES = {
    "en": ("eng_Latn", "15af884c2b5994fdc71199e79d553a1864b08ce1b31894aa87f6be925a064a31"),
    "es": ("spa_Latn", "04741f3bc179d9d21a71d5fc0fa3eb1873986d0bef1ad47fbbbb3f710428a5b9"),
    "ja": ("jpn_Jpan", "c5cc2184b7468196ea8a1c37382ab9e80640edd410266a381a42a05cbc0d2605"),
    "ko": ("kor_Hang", "e995f945e9dd7a87ed9c2c727b3fac01cf0e82fa94989cf448266d4f1c136fe2"),
}
INSTRUCTIONS = {
    "en": "Choose the correct answer from the passage. Reply with just one digit: 1, 2, 3, or 4.",
    "es": "Elige la respuesta correcta según el texto. Responde con un solo número: 1, 2, 3 o 4.",
    "ja": "文章に基づいて正しい答えを選んでください。1、2、3、4のいずれかの数字だけで答えてください。",
    "ko": "지문에 근거하여 정답을 고르세요. 1, 2, 3, 4 중 숫자 하나만 답하세요.",
}
TOOL_QUESTIONS = {
    "en": "Will the selected tool accept or reject the supplied input? Reply with ACCEPT or REJECT only.",
    "es": "¿La herramienta aceptará o rechazará esta entrada? Responde solo ACCEPT o REJECT.",
    "ja": "選択したツールはこの入力を受け付けますか、それとも拒否しますか。ACCEPTかREJECTだけで答えてください。",
    "ko": "선택한 도구가 이 입력을 수락할까요, 거부할까요? ACCEPT 또는 REJECT만 답하세요.",
}


def public_cases(folder):
    sources = {}
    for language, (name, digest) in FILES.items():
        raw = (folder / f"{name}.jsonl").read_bytes()
        assert sha256(raw).hexdigest() == digest, language
        rows = [json.loads(line) for line in raw.splitlines()]
        sources[language] = {(row["link"], row["question_number"]): row for row in rows}
        assert len(rows) == len(sources[language]) == 900, language
    common = set.intersection(*(set(source) for source in sources.values()))

    def sample_key(item):
        return sha256(json.dumps(["255", *item], ensure_ascii=False).encode()).hexdigest()

    cases, passages = [], set()
    for item in sorted(common, key=sample_key):
        if item[0] not in passages:
            cases.append(item)
            passages.add(item[0])
        if len(cases) == SAMPLE:
            break
    assert len(cases) == SAMPLE
    return {language: [(sample_key(item), source[item]) for item in cases] for language, source in sources.items()}


def question(language, entry):
    choices = "\n".join(f"{number}. {entry[f'mc_answer{number}']}" for number in range(1, 5))
    content = "\n\n".join((INSTRUCTIONS[language], entry["flores_passage"], entry["question"], choices))
    return [{"role": "user", "content": content}]


def selected(content):
    match = re.fullmatch(r"\s*([1-4])\s*[.)]?\s*", content) if isinstance(content, str) else None
    return match[1] if match else None


def direct(messages):
    return api("chat", {"model": MODEL, "messages": messages, "stream": False, "think": False, "keep_alive": "2m",
                        "options": {"seed": 47, "temperature": 0, "num_ctx": CONTEXT_TOKENS,
                                    "num_predict": REPLY_TOKENS}})["message"]["content"]


def public_trial(client, dataset, *, exact_parity, direct_messages=None):
    rows, correct, agreement, durations = [], Counter(), [], []
    for language, examples in dataset.items():
        for i, (identity, entry) in enumerate(examples):
            message = question(language, entry)
            start = perf_counter()
            status, answer = client.request("POST", "/v2/chat", {"messages": message})
            elapsed = perf_counter() - start
            success = status == 200 and answer["status"] == "completed" and answer["forecast"] is None
            content = answer["content"] if success else None
            target, choice = entry["correct_answer_num"], selected(content)
            durations.append(elapsed)
            correct[language] += choice == target
            if i < 4:
                raw = direct(message if direct_messages is None else direct_messages(message))
                agreement.append(success and (choice == target) == (selected(raw) == target)
                                 and (choice is None) == (selected(raw) is None)
                                 and (not exact_parity or choice == selected(raw)))
            rows.append({"language": language, "case": identity, "expected": target, "choice": choice, "http": status,
                         "seconds": round(elapsed, 5)})
        print(f"{language} {correct[language]}/{SAMPLE}", file=sys.stderr, flush=True)
    p95 = sorted(durations)[ceil(0.95 * len(durations)) - 1]
    return {"rows": rows, "correct": dict(correct), "total": len(rows), "p95_seconds": p95,
            "direct_agreement": sum(agreement), "direct_comparisons": len(agreement),
            "passed": sum(correct.values()) / len(rows) >= .75 and min(correct.values()) / SAMPLE >= .65
            and p95 <= 15 and all(agreement)}


def linked_tool_trial(reader, writer, schema, database):
    scope = "sqlite-cap"
    event_path = f"{API}/{scope}/events"
    with closing(sqlite3.connect(":memory:")) as db:
        for index, value in enumerate((1, 3, 4, 6)):
            accepted = db.execute("SELECT ? <= 3", (value,)).fetchone()[0]
            append(writer, scope, event(schema, f"observed-{index}", index, "observe", point=index,
                                       rejected=1 - accepted))

    def request(value, language):
        forecast = {"payload": value, "context": {}, "schema_sha256": schema.digest}
        status, direct_value = reader.request("POST", f"{API}/{scope}/forecast", forecast)
        assert status == 200
        status, reply = reader.request("POST", "/v2/chat", {
            "messages": [{"role": "user", "content": TOOL_QUESTIONS[language]}],
            "tool_context": {"scope": scope, "forecast": forecast},
        })
        assert status == 200 and reply["forecast"] == direct_value
        return reply

    before = Ledger(database).get(scope)
    results = []
    for value, expected in ((1, "ACCEPT"), (6, "REJECT")):
        for language in TOOL_QUESTIONS:
            reply = request(value, language)
            answer = reply["content"].strip().rstrip(".").upper()
            results.append({"language": language, "value": value, "expected": expected, "matched": answer == expected})
    abstained = request(99, "ko")
    assert abstained["status"] == "abstained" and abstained["content"] is None
    assert Ledger(database).get(scope) == before
    return ({"rows": results, "correct": sum(row["matched"] for row in results),
             "abstention_preserved": True, "ledger_unchanged": True,
             "passed": all(row["matched"] for row in results)}, before)


@contextmanager
def backend_relay(*, transform=None):
    offline = Event()

    class Handler(BaseHTTPRequestHandler):
        def relay(self):
            if offline.is_set():
                self.send_error(503)
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if transform is not None and self.path == "/api/chat" and body:
                body = json.dumps(transform(json.loads(body))).encode()
            try:
                with closing(HTTPConnection("127.0.0.1", 11434, timeout=125)) as provider:
                    provider.request(self.command, self.path, body or None, {"Content-Type": "application/json"})
                    upstream = provider.getresponse()
                    payload = upstream.read()
                    self.send_response(upstream.status)
                    self.send_header("Content-Type", upstream.getheader("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
            except OSError:
                self.close_connection = True

        do_GET = relay
        do_POST = relay

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as relay:
        worker = Thread(target=relay.serve_forever, daemon=True)
        worker.start()
        try:
            yield relay.server_port, offline
        finally:
            relay.shutdown()
            worker.join()


def prepare(read, write):
    status, state = read.request("GET", "/v2/chat/ready")
    assert status in (200, 503)
    before = state["ready"]
    start = perf_counter()
    write.timeout = 130
    try:
        status, result = write.request("POST", "/v2/chat/warmup")
    finally:
        write.timeout = 10
    elapsed = perf_counter() - start
    assert status == 200 and result == {"ready": True} and elapsed <= 120
    assert read.request("GET", "/v2/chat/ready") == (200, {"ready": True})
    return {"already_resident": before, "seconds": elapsed}


def outage(read, schema, database, frozen):
    unavailable, _ = read.request("POST", "/v2/chat", {"messages": [{"role": "user", "content": "Hello"}]})
    status, forecast = read.request("POST", f"{API}/sqlite-cap/forecast",
                                    {"payload": 6, "context": {}, "schema_sha256": schema.digest})
    return (unavailable == 503 and status == 200 and forecast["revision"] == frozen[0]
            and forecast["probability"] > .5 and Ledger(database).get("sqlite-cap") == frozen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--prepared", action="store_true")
    args = parser.parse_args()
    signal.alarm(900 if args.prepared else 720)
    start = monotonic()
    check_model()
    cases = public_cases(args.dataset)
    schema = ToolSchema({"type": "integer"})
    backend = backend_relay() if args.prepared else nullcontext((11434, None))
    with TemporaryDirectory(prefix="rtm-conversation-") as temp, backend as (port, offline):
        directory = Path(temp)
        database = directory / "evidence.sqlite3"
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({"scopes": [{"name": "sqlite-cap", "schema": schema.document, "compound": False,
                                                   "points": [{"payload": n, "context": {}} for n in (1, 3, 4, 6)]}]}))
        viewer, executor = (secrets.token_hex(24) for _ in range(2))
        for name, token in (("viewer", viewer), ("executor", executor)):
            (directory / name).write_text(token)
        common = ("--checkpoint", str(args.checkpoint), "--schema-manifest", str(manifest),
                  "--memory-weights", str(args.weights), "--chat-model", MODEL, "--chat-digest", DIGEST, "--chat-port", str(port))
        startup = None
        with serve(directory, common, database, viewer, executor) as (process, read, write):
            read.timeout = 55
            if args.prepared:
                startup = prepare(read, write)
                print(json.dumps({"preparation": startup}), file=sys.stderr, flush=True)
            public = public_trial(read, cases, exact_parity=args.prepared)
            tool, frozen = linked_tool_trial(read, write, schema, database)
            if args.prepared:
                offline.set()
                unaffected = (outage(read, schema, database, frozen) and process.poll() is None
                              and read.request("GET", "/v2/chat/ready") == (503, {"ready": False})
                              and read.request("GET", "/readyz", auth=False) == (200, {"ready": True}))
        if not args.prepared:
            with serve(directory, (*common, "--chat-port", str(new_port())), database, viewer, executor) as (_, read, _write):
                unaffected = outage(read, schema, database, frozen)
    accepted = public["passed"] and tool["passed"] and unaffected
    print(json.dumps({"run": 256 if args.prepared else 255, "decision": "keep" if accepted else "discard",
                      "seconds": monotonic() - start, "preparation": startup,
                      "model": MODEL, "digest": DIGEST, "datasetRevision": REVISION, "public": public,
                      "linked_tool": tool, "outage_isolated": unaffected}, indent=2))


if __name__ == "__main__":
    main()
