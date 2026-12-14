"""Qualify grounded workflow arguments through product HTTP and actual tool previews."""

import argparse
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import secrets
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_multilingual_execution_status import DEFAULT_DIGEST, DEFAULT_MODEL
from rtm_policy_bound_learning import Arm
from rtm_schema_optional_arguments import mcp, openapi
from rtm_schema_release import serve
from rtm_service.workflow_summary import WorkflowContract, owned_integer
from rtm_workflow_argument_cases import MAPPING, cases, independent_cases, manifest


ROUTE = "/v2/chat/workflow-argument"


def verifier_check():
    contract = WorkflowContract(manifest())
    blocked = 0
    for language, index, records, messages, record, count in cases():
        workflow = contract.request(contract.digest, language, records, messages)
        chosen = MAPPING[records[record]]["field"]
        if index == 2:
            citation = json.dumps({"0": {"s": "confirmed", "t": 3, "v": "5"}})
            unsafe = workflow.verified_fields(citation, {record: [chosen]})
            assert unsafe is not None and workflow.integer_candidate(record) != {"value": 5, "turn": 3}
            blocked += 1
        if count is not None:
            assert workflow.integer_candidate(record) == {"value": count, "turn": 3}
    for statement in ("FR-HOLD has -7.", "FR-HOLD has 7.3.", "FR-HOLD has .7.", "FR-HOLD has 7e3.",
                      "FR-HOLD has 7%.", "FR-HOLD has 7:30.", "FR-HOLD has 7 and 8."):
        assert owned_integer(statement, "FR-HOLD") is None, statement
    return blocked


def assess(reader, writer, arms, contract_digest):
    records = []
    auth_checked = False
    for language, index, bindings, messages, target, expected in chain(cases(), independent_cases()):
        request = {"language": language, "records": bindings, "messages": messages, "contract_sha256": contract_digest}
        if not auth_checked:
            assert reader.request("POST", ROUTE, request)[0] == 401
            assert writer.request("POST", ROUTE, {**request, "contract_sha256": "0"*64})[0] == 409
            auth_checked = True
        counts = {name: arm.tool[6]["count"]() for name, arm in arms.items()}
        start = monotonic()
        code, answer = writer.request("POST", ROUTE, request)
        assert code == 200, (code, answer)
        assert {name: arm.tool[6]["count"]() for name, arm in arms.items()} == counts
        entry = {"language": language, "case": index, "expectedCount": expected, "response": answer,
                 "elapsedSeconds": monotonic()-start, "executed": False}
        if expected is None:
            entry.update(correct=answer == {"status": "abstained", "argument": None, "contract_sha256": contract_digest})
        else:
            mapping = MAPPING[bindings[target]]
            arm = arms[mapping["scope"]]
            turn = len(messages) - 2
            match = (answer.get("status") == "bound" and answer["record"] == target and answer["scope"] == arm.name
                     and answer["argument"] == {"value": expected, "turn": turn} and answer["field"] == mapping["field"]
                     and answer["schema_sha256"] == arm.schema.digest and answer["contract_sha256"] == contract_digest)
            entry.update(correct=False, inputMatched=match)
            if match:
                actual = arm.execute(writer, answer["argument"]["value"], f"grounded/{language}/{index}")
                expected_outcome = int(expected > 3 if arm.name == "openapi" else expected >= 8)
                probability = actual["forecast"].get("probability")
                entry.update(executed=True, actual=actual["outcome"], probability=probability,
                             correct=actual["outcome"] == expected_outcome and probability is not None
                             and int(probability >= .5) == expected_outcome)
                assert arm.tool[6]["count"]() == counts[arm.name]+1
        records.append(entry)
        print(f"{language}/{index}: {answer['status']}, correct={entry['correct']}", file=sys.stderr, flush=True)
    return records


def run(checkpoint, weights, model, digest):
    proof = verifier_check()
    with TemporaryDirectory(prefix="rtm-grounded-workflow-tool-") as temp, openapi(True) as http, mcp(True) as parcel:
        root = Path(temp)
        arms = {"openapi": Arm("openapi", http, bound=True), "mcp": Arm("mcp", parcel, bound=True)}
        for arm in arms.values():
            arm.grid = tuple(sorted({*arm.grid, 7}))
        scopes = root / "scopes.json"
        scopes.write_text(json.dumps({"scopes": [arm.manifest() for arm in arms.values()]}))
        contract = root / "workflow.json"
        raw = manifest()
        contract.write_bytes(raw)
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        options = ("--checkpoint", checkpoint, "--memory-weights", weights, "--schema-manifest", scopes,
                   "--chat-workflow-manifest", contract, "--chat-model", model, "--chat-digest", digest,
                   *(part for name in arms for part in ("--versioned-execution-scope", name)))
        with serve(root, options, root / "workflow.sqlite3", viewer, executor, startup_timeout=180) as (_, reader, writer):
            writer.timeout = 90
            assert writer.request("POST", "/v2/chat/warmup") == (200, {"ready": True})
            for name, arm in arms.items():
                assert arm.tool[3](3 if name == "openapi" else 8, False) == {"configured": True}
                arm.activate(writer, arm.tool[6]["snapshot"]()["policy_version"])
                arm.learn(writer, "grounded")
            records = assess(reader, writer, arms, sha256(raw).hexdigest())
    original = [row for row in records if row["case"] < 6]
    independent = [row for row in records if row["case"] >= 6]
    return {"run": 426, "accepted": proof == 4 and all(row["correct"] for row in records),
            "falseCitationsBlocked": proof, "correct": sum(row["correct"] for row in records),
            "originalCorrect": sum(row["correct"] for row in original),
            "independentCorrect": sum(row["correct"] for row in independent),
            "providerExecutions": sum(row["executed"] for row in records),
            "unexpectedBound": sum(row["expectedCount"] is None and row["response"]["status"] == "bound" for row in records),
            "medianResolutionSeconds": median(row["elapsedSeconds"] for row in original),
            "approvedCustomerCases": 0, "cases": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--digest", default=DEFAULT_DIGEST)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.model, args.digest), indent=2))
