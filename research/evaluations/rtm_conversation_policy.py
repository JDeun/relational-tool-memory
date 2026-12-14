"""Compare a factual revision instruction with the same pinned product and model."""

import argparse
import json
from pathlib import Path
import secrets
import signal
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic

from rtm_conversation_revisions import FIXTURES, single
from rtm_grounded_conversations import (
    REVISION, backend_relay, linked_tool_trial, outage, prepare, public_cases, public_trial,
)
from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import serve
from structured_causal_discovery import DIGEST, MODEL, check_model


HELD_OUT = {
    "en": (
        ("library loan", "RTM-EL52", "2028-02-09", "2028-02-19", "River Branch", "Ivy Desk"),
        ("repair assignment", "RTM-ER64", "Moss Crew", "Fern Crew", "2028-03-05", "13:27"),
        ("building inspection", "RTM-EI76", "07:26", "08:52", "2028-04-07", "East Stairwell"),
    ),
    "es": (
        ("préstamo", "RTM-SL53", "2028-05-09", "2028-05-19", "Biblioteca Luna", "Mesa Azul"),
        ("reparación", "RTM-SR65", "Equipo Palma", "Equipo Nube", "2028-06-05", "11:27"),
        ("inspección", "RTM-SI77", "08:26", "09:52", "2028-07-07", "Escalera Sur"),
    ),
    "ja": (
        ("貸出", "RTM-JL54", "2028-08-09", "2028-08-19", "朝霧分館", "白鳥窓口"),
        ("修理", "RTM-JR66", "竹の班", "松の班", "2028-09-05", "15:27"),
        ("点検", "RTM-JI78", "09:26", "10:52", "2028-10-07", "西側階段"),
    ),
    "ko": (
        ("대출", "RTM-KL55", "2028-11-09", "2028-11-19", "노을 도서관", "푸른 창구"),
        ("수리", "RTM-KR67", "갈대팀", "해송팀", "2028-12-05", "17:27"),
        ("점검", "RTM-KI79", "10:26", "11:52", "2028-01-07", "북쪽 계단실"),
    ),
}
POLICY_MESSAGE = {
    "role": "system",
    "content": (
        "Answer in the requested language and format. Preserve exact user-supplied names, identifiers and values "
        "when they are part of the requested answer. When the user corrects a fact, use their latest value as current. "
        "For a requested rewrite, write the full revised answer, keeping other relevant facts and omitting superseded values."
    ),
}


def paired_trial(reader, control):
    details = {language: {} for language in HELD_OUT}
    for i in range(3):
        for j, (language, cases) in enumerate(HELD_OUT.items()):
            row = {}
            order = ("baseline", "candidate") if (i + j) % 2 == 0 else ("candidate", "baseline")
            for arm in order:
                if arm == "baseline":
                    control.set()
                else:
                    control.clear()
                row[arm] = single(reader, language, cases[i])
            identity = cases[i][1]
            details[language][identity] = row
            print(identity, {arm: result["passed"] for arm, result in row.items()}, file=sys.stderr, flush=True)
    control.clear()
    scores = {arm: {language: sum(case[arm]["passed"] for case in cases.values())
                    for language, cases in details.items()} for arm in ("baseline", "candidate")}
    before, after = scores["baseline"], scores["candidate"]
    passed = sum(after.values()) >= 10 and all(after[language] >= max(2, before[language]) for language in HELD_OUT)
    return {"details": details, "scores": scores, "passed": passed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    signal.alarm(1080)
    start = monotonic()
    check_model()
    cases = public_cases(args.dataset)
    schema = ToolSchema({"type": "integer"})
    control = Event()

    def transform(request):
        messages = request["messages"]
        if not control.is_set() and messages and messages[0]["role"] == "user":
            request["messages"] = [POLICY_MESSAGE, *messages]
        return request

    with TemporaryDirectory(prefix="rtm-conversation-policy-") as temp, backend_relay(transform=transform) as (port, offline):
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
        with serve(directory, common, database, viewer, executor) as (process, read, write):
            read.timeout = 55
            prep = prepare(read, write)
            print(json.dumps({"preparation": prep}), file=sys.stderr, flush=True)
            paired = paired_trial(read, control)
            diagnostics = [single(read, "ko", FIXTURES["ko"][index]) for index in (0, 2)]
            print(f"Korean regression: {[row['passed'] for row in diagnostics]}", file=sys.stderr, flush=True)
            release = None
            if paired["passed"] and all(row["passed"] for row in diagnostics):
                public = public_trial(read, cases, exact_parity=True,
                                      direct_messages=lambda messages: [POLICY_MESSAGE, *messages])
                tool, frozen = linked_tool_trial(read, write, schema, database)
                offline.set()
                unaffected = (outage(read, schema, database, frozen) and process.poll() is None
                              and read.request("GET", "/v2/chat/ready") == (503, {"ready": False})
                              and read.request("GET", "/readyz", auth=False) == (200, {"ready": True}))
                passed = (public["passed"] and sum(public["correct"].values()) >= 87
                          and min(public["correct"].values()) >= 20 and tool["passed"] and unaffected)
                release = {"public": public, "linked_tool": tool, "outage_isolated": unaffected, "passed": passed}
    print(json.dumps({"run": 258, "decision": "keep" if release and release["passed"] else "discard",
                      "seconds": monotonic() - start, "preparation": prep, "model": MODEL, "digest": DIGEST,
                      "dataset_revision": REVISION, "paired": paired, "diagnostics": diagnostics,
                      "release": release}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
