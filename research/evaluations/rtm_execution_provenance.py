from hashlib import sha256
import hmac
import json
from pathlib import Path
import secrets
import subprocess
import sys

from rtm_evidence_quorum import independent_majority
from rtm_service.ledger import canonical


RECEIPT_FIELDS = {"worker", "execution", "scope", "revision", "request_sha256", "outcome"}


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def authenticate(body, key):
    return hmac.digest(key, canonical(body).encode(), "sha256").hex()


def verified_observations(receipts, registry, command):
    expected = digest(command)
    accepted, conflicts = {}, set()
    for receipt in receipts:
        if not isinstance(receipt, dict) or receipt.keys() != {"body", "authentication"}:
            continue
        body = receipt["body"]
        if not isinstance(body, dict) or body.keys() != RECEIPT_FIELDS:
            continue
        worker, execution = body["worker"], body["execution"]
        if not isinstance(worker, str) or worker not in registry or type(execution) is not int or execution < 1:
            continue
        if (not isinstance(body["scope"], str) or type(body["revision"]) is not int
                or not isinstance(body["request_sha256"], str) or type(body["outcome"]) is not int or body["outcome"] not in (0, 1)):
            continue
        key, _ = registry[worker]
        tag = receipt["authentication"]
        if not isinstance(tag, str) or len(tag) != 64 or not tag.isascii():
            continue
        if not hmac.compare_digest(authenticate(body, key), tag):
            continue
        journal_key = (worker, execution)
        previous = accepted.setdefault(journal_key, body)
        if previous != body:
            conflicts.add(journal_key)
    return [(tuple(command["point"]), registry[worker][1], body["outcome"])
            for (worker, execution), body in sorted(accepted.items())
            if (worker, execution) not in conflicts and body["request_sha256"] == expected
            and body["scope"] == command["scope"] and body["revision"] == command["revision"]]


def run_worker():
    configuration = json.loads(sys.stdin.read())
    receipts = []
    for execution, command in enumerate(configuration["commands"], 1):
        try:
            json.loads(command["input"], strict=bool(command["point"][0]))
            outcome = 0
        except json.JSONDecodeError:
            outcome = 1
        body = {"worker": configuration["worker"], "execution": execution, "scope": command["scope"],
                "revision": command["revision"], "request_sha256": digest(command), "outcome": outcome}
        receipts.append({"body": body, "authentication": authenticate(body, bytes.fromhex(configuration["key"]))})
    print(json.dumps(receipts))


def execute(worker, key, commands):
    completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker"], check=True, capture_output=True,
                               text=True, timeout=10,
                               input=json.dumps({"worker": worker, "key": key.hex(), "commands": commands}))
    return json.loads(completed.stdout)


def verify():
    command = {"scope": "native-json", "revision": 7, "point": [1, 1], "input": '"left\nright"'}
    variants = [command, {**command, "revision": 6}, {**command, "scope": "different-scope"},
                {**command, "input": '"clean string"', "point": [1, 0]}]
    registry = {f"worker-{i}": (secrets.token_bytes(32), f"domain-{i}") for i in range(5)}
    packs = [execute(worker, key, variants) for worker, (key, _) in registry.items()]
    authentic = [pack[0] for pack in packs]
    assert len(authentic) == 5 and all(r["body"]["outcome"] == 1 for r in authentic)
    baseline = verified_observations(authentic, registry, command)
    assert len(baseline) == 5 and len({group for _, group, _ in baseline}) == 5
    assert independent_majority(baseline, minimum_agreement=4) == [(tuple(command["point"]), 1)]
    copies = [authentic[0]] * 7 + authentic
    assert verified_observations(copies, registry, command) == baseline
    assert verified_observations(list(reversed(copies)), registry, command) == baseline

    changed = {**authentic[0], "body": {**authentic[0]["body"], "outcome": 0}}
    unknown = execute("unregistered", secrets.token_bytes(32), [command])[0]
    negative = [changed, unknown, *packs[0][1:]]
    assert verified_observations(negative, registry, command) == []
    assert verified_observations(copies + negative, registry, command) == baseline
    contradictory_body = changed["body"]
    contradictory = {"body": contradictory_body, "authentication": authenticate(contradictory_body, registry["worker-0"][0])}
    conflict = verified_observations(authentic + [contradictory], registry, command)
    assert len(conflict) == 4 and all(group != "domain-0" for _, group, _ in conflict)
    assert verified_observations([contradictory, *authentic], registry, command) == conflict

    shared = {worker: (key, group if worker == "worker-4" else "shared-capture")
              for worker, (key, group) in registry.items()}
    shared_evidence = verified_observations(copies, shared, command)
    assert len({group for _, group, _ in shared_evidence}) == 2
    assert independent_majority(shared_evidence, minimum_agreement=4) == []
    # The same authenticated receipts support different assumptions about common failure domains.
    return {"run": 201, "realTool": "Python json decoder", "registeredProcesses": len(packs),
            "independentGroups": 5, "knownSharedGroups": 2, "duplicateDeliveriesCollapsed": 7,
            "rejectedTestReceipts": len(negative), "equivocatingExecutionsExcluded": 1,
            "independentConfirmed": True, "knownSharedAbstained": True, "orderIndependent": True,
            "independenceRequiresCorrectRegistry": True, "decision": "keep"}


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        run_worker()
    else:
        print(json.dumps(verify(), indent=2))
