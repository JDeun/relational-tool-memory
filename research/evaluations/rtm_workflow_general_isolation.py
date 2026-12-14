"""Check public reading and tool isolation with workflow argument binding enabled."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_grounded_conversations import FILES, backend_relay, direct, prepare, public_cases, question, selected
from rtm_multilingual_execution_status import DEFAULT_DIGEST, DEFAULT_MODEL
from rtm_policy_bound_learning import Arm
from rtm_schema_optional_arguments import mcp, openapi
from rtm_schema_release import serve
from rtm_service.ledger import Ledger
from rtm_workflow_argument_cases import manifest


SAMPLE = 8


def sample(directory):
    prior = public_cases(directory)
    used = {row["link"] for _, row in prior["en"]}
    datasets = {}
    for language, (filename, fingerprint) in FILES.items():
        raw = (directory / f"{filename}.jsonl").read_bytes()
        assert sha256(raw).hexdigest() == fingerprint
        parsed = [json.loads(line) for line in raw.splitlines()]
        datasets[language] = {(row["link"], row["question_number"]): row for row in parsed}
    candidates = set.intersection(*(set(dataset) for dataset in datasets.values()))
    chosen = []
    for link, number in sorted(candidates, key=lambda key: sha256(f"rtm-428/{key[0]}/{key[1]}".encode()).digest()):
        if link not in used:
            used.add(link)
            chosen.append((link, number))
            if len(chosen) == SAMPLE:
                break
    assert len(chosen) == SAMPLE
    return {language: [dataset[key] for key in chosen] for language, dataset in datasets.items()}


def general_queries(reader, datasets):
    rows = []
    for language, records in datasets.items():
        for entry in records:
            messages = question(language, entry)
            start = monotonic()
            response, answer = reader.request("POST", "/v2/chat", {"messages": messages})
            elapsed = monotonic()-start
            assert response == 200 and answer["status"] == "completed" and answer["forecast"] is None, answer
            choice, baseline = selected(answer["content"]), selected(direct(messages))
            identity = sha256(f'{entry["link"]}/{entry["question_number"]}'.encode()).hexdigest()
            rows.append({"language": language, "case": identity, "choice": choice,
                         "direct": baseline, "correct": choice == entry["correct_answer_num"], "seconds": elapsed})
        print(f"{language}: {sum(row['language'] == language for row in rows)}/{SAMPLE} public queries",
              file=sys.stderr, flush=True)
    return rows


def forecast_snapshot(writer, scope):
    version = scope.tool[6]["snapshot"]()["policy_version"]
    query = {"attempt": ("a" if scope.name == "openapi" else "b")*64,
             "policy_version": version, "forecast": scope.query(2)}
    code, result = writer.request("POST", scope.route + "/versioned-forecast", query)
    assert code == 200 and result["status"] == "predicted", result
    return result


def run(checkpoint, weights, dataset):
    datasets = sample(dataset)
    with TemporaryDirectory(prefix="rtm-workflow-general-") as temp, backend_relay() as (port, offline), +            openapi(True) as http, mcp(True) as parcel:
        root = Path(temp)
        arms = (Arm("openapi", http, bound=True), Arm("mcp", parcel, bound=True))
        scope_file = root / "scopes.json"
        scope_file.write_text(json.dumps({"scopes": [arm.manifest() for arm in arms]}))
        contract = root / "workflow.json"
        contract.write_bytes(manifest())
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        database = root / "isolation.sqlite3"
        options = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", scope_file,
                   "--chat-workflow-manifest", contract, "--chat-model", DEFAULT_MODEL, "--chat-digest", DEFAULT_DIGEST,
                   "--chat-port", str(port), *(part for arm in arms for part in ("--versioned-execution-scope", arm.name)))
        with serve(root, options, database, viewer, executor, startup_timeout=180) as (_, reader, writer):
            reader.timeout = 60
            prepare(reader, writer)
            for arm in arms:
                arm.activate(writer, arm.tool[6]["snapshot"]()["policy_version"])
                arm.learn(writer, "general-isolation")
            before = [forecast_snapshot(writer, arm) for arm in arms]
            ledger = Ledger(database)
            snapshots = [ledger.get(arm.name) for arm in arms]
            calls = [arm.tool[6]["count"]() for arm in arms]
            rows = general_queries(reader, datasets)
            offline.set()
            code, _ = reader.request("POST", "/v2/chat", {"messages": [{"role": "user", "content": "Hello"}]})
            assert code == 503 and [forecast_snapshot(writer, arm) for arm in arms] == before
            assert [ledger.get(arm.name) for arm in arms] == snapshots
            assert [arm.tool[6]["count"]() for arm in arms] == calls
    correct = Counter(row["language"] for row in rows if row["correct"])
    agreement = sum(row["choice"] == row["direct"] for row in rows)
    p95 = sorted(row["seconds"] for row in rows)[ceil(.95*len(rows))-1]
    return {"run": 428, "accepted": agreement == len(rows) and sum(correct.values()) >= 24
            and len(correct) == 4 and min(correct.values()) >= 5 and p95 <= 15,
            "exactDirectAgreement": agreement, "rows": rows, "correctByLanguage": dict(correct), "p95Seconds": p95,
            "providerCallsFromChat": 0, "journalsUnchanged": True, "forecastsAvailableDuringChatOutage": 2,
            "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.dataset), indent=2))
