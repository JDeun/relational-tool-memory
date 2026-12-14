"""Evaluate the authenticated factual-summary route on held-out conversations."""

import argparse
import json
from math import ceil
from pathlib import Path
import secrets
import signal
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

from rtm_conversation_revisions import single
from rtm_grounded_conversations import (
    REVISION, backend_relay, linked_tool_trial, outage, prepare, public_cases, question, selected,
)
from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import serve
from structured_causal_discovery import DIGEST, MODEL, check_model


CASES = {
    "en": (
        ("visitor access", "RTM-EV81", "10:19", "14:36", "2029-09-04", "Green Pavilion"),
        ("invoice", "RTM-EB82", "€184.20", "€192.70", "2029-10-08", "Quill Studio"),
        ("order", "RTM-EO83", "Atlas Model", "Ridge Model", "2029-11-27", "Maple Counter"),
    ),
    "es": (
        ("entrada", "RTM-SV84", "13:29", "16:46", "2029-01-14", "Pabellón Nieve"),
        ("facturación", "RTM-SB85", "€189,20", "€196,70", "2029-02-18", "Estudio Brisa"),
        ("pedido", "RTM-SO86", "Modelo Valle", "Modelo Lago", "2029-03-17", "Mostrador Fresno"),
    ),
    "ja": (
        ("入館", "RTM-JV87", "14:29", "17:46", "2029-04-24", "月影館"),
        ("請求", "RTM-JB88", "18,920円", "19,670円", "2029-05-28", "こもれび工房"),
        ("注文", "RTM-JO89", "海風モデル", "朝凪モデル", "2029-06-07", "楓カウンター"),
    ),
    "ko": (
        ("출입", "RTM-KV90", "08:19", "11:26", "2029-07-24", "하늘 정원관"),
        ("청구", "RTM-KB91", "189,200원", "196,700원", "2029-08-28", "산호 작업실"),
        ("주문", "RTM-KO92", "수평선 모델", "물결 모델", "2029-09-07", "은행나무 창구"),
    ),
}
VERIFIED = "/v2/chat/verified-summary"


class TimedRoute:
    def __init__(self, client, path):
        self.client, self.path, self.durations = client, path, []

    def request(self, method, _path, body):
        start = perf_counter()
        output = self.client.request(method, self.path, body)
        self.durations.append(perf_counter() - start)
        return output


def paired(reader):
    routes = {"baseline": TimedRoute(reader, "/v2/chat"), "candidate": TimedRoute(reader, VERIFIED)}
    rows = {language: [] for language in CASES}
    for i in range(3):
        for j, (language, sample) in enumerate(CASES.items()):
            order = ("baseline", "candidate") if (i + j) % 2 == 0 else ("candidate", "baseline")
            case = {arm: single(routes[arm], language, sample[i]) for arm in order}
            rows[language].append(case)
            print(sample[i][1], {arm: values["passed"] for arm, values in case.items()}, file=sys.stderr, flush=True)
    scores = {arm: {language: sum(row[arm]["passed"] for row in cases) for language, cases in rows.items()}
              for arm in routes}
    before, after = scores["baseline"], scores["candidate"]
    durations = sorted(routes["candidate"].durations)
    p95 = durations[ceil(.95 * len(durations)) - 1]
    stale = sum(row["candidate"]["revision"]["retained_obsolete"] for cases in rows.values() for row in cases
                if row["candidate"].get("second_status") == 200)
    passed = (sum(after.values()) >= 10 and all(after[lang] >= max(2, before[lang]) for lang in CASES)
              and stale == 0 and p95 <= 25)
    return {"scores": scores, "p95_seconds": p95, "stale_delivered": stale, "rows": rows,
            "attempted_requests": len(durations), "passed": passed}


def dialogue_parity(reader, cases):
    archive = Path(__file__).resolve().parents[1] / "results" / "rtm-autoresearch-256.json"
    originals = {(row["language"], row["case"]): row["choice"]
                 for row in json.loads(archive.read_bytes())["public"]["rows"]}
    agree = []
    for language, examples in cases.items():
        for identity, entry in examples[:4]:
            status, answer = reader.request("POST", "/v2/chat", {"messages": question(language, entry)})
            agree.append(status == 200 and answer["forecast"] is None
                         and selected(answer["content"]) == originals[language, identity])
    return {"matched": sum(agree), "cases": len(agree), "passed": all(agree)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(1620)
    start = monotonic()
    check_model()
    cases = public_cases(args.dataset)
    schema = ToolSchema({"type": "integer"})
    with TemporaryDirectory(prefix="rtm-summary-holdout-") as temp, backend_relay() as (port, offline):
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
            holdout = paired(read)
            everyday = dialogue_parity(read, cases)
            tool, frozen = linked_tool_trial(read, write, schema, database)
            offline.set()
            status, _ = read.request("POST", VERIFIED, {"messages": [{"role": "user", "content": "Confirm 11:00."}]})
            isolated = (status == 503 and outage(read, schema, database, frozen) and process.poll() is None
                        and read.request("GET", "/readyz", auth=False) == (200, {"ready": True}))
    passed = holdout["passed"] and everyday["passed"] and tool["passed"] and isolated
    print(json.dumps({"run": 263, "decision": "keep" if passed else "discard", "seconds": monotonic() - start,
                      "model": MODEL, "digest": DIGEST, "dataset_revision": REVISION, "preparation": prep,
                      "holdout": holdout, "dialogue_parity": everyday, "linked_tool": tool, "outage_isolated": isolated},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
