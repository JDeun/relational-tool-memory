import argparse
import json
from pathlib import Path
from random import Random
import secrets
from tempfile import TemporaryDirectory

from starlette.testclient import TestClient

from rtm_evidence_quorum import independent_majority
from rtm_execution_provenance import digest, execute, verified_observations
from rtm_service.api import create_app
from rtm_service.ledger import Ledger
from rtm_service.memory import MemoryEngine
from rtm_service.model import QwenRuntime, proposal
from rtm_service.workflow import OperationalForecast
from learned_relation_proposals import table


FIELDS = tuple(f"f{i}" for i in range(7))


def replay(client):
    observed, truths, (damage, *_) = table(7, 2, "and", Random("rtm/204/native-json"), lambda *_: 0)
    actual = truths[0]
    strict, = set(actual[1]) - {damage}
    probe_fields = [field for i, field in enumerate(FIELDS) if i != damage]

    def command(bits, scope, revision):
        return {"scope": scope, "revision": revision, "point": [bits[strict], bits[damage], *bits],
                "input": '"left\nright"' if bits[damage] else '"leftright"'}

    def request(method, path, body=None, status=200):
        response = client.request(method, path, json=body)
        assert response.status_code == status, (path, response.status_code, response.text)
        return response.json()

    def event(path, revision, name, **fields):
        return request("POST", path + "/events", {"type": name, "event_id": f"revision-{revision}",
                        "expected_revision": revision, **fields}, 201)["revision"]

    scope = "verified-provenance"
    path = f"/v1/memories/{scope}"
    shared = "/v1/memories/shared-provenance"
    for endpoint in (path, shared):
        request("PUT", endpoint, {"fields": FIELDS, "probe_fields": probe_fields}, 201)
    commands = [command(bits, scope, 0) for bits in sorted({bits for bits, _ in observed})]
    registry = {f"capture-{i}": (secrets.token_bytes(32), f"lane-{i}") for i in range(5)}
    packs = [execute(name, key, commands) for name, (key, _) in registry.items()]
    known_shared = {name: (key, "shared-lane") for name, (key, _) in registry.items()}
    records = []
    for i, cmd in enumerate(commands):
        receipts = [pack[i] for pack in packs]
        replayed = receipts + [receipts[0]] * 7
        valid = verified_observations(replayed, registry, cmd)
        votes = independent_majority(valid, minimum_agreement=4)
        assert len(votes) == 1 and not independent_majority(verified_observations(replayed, known_shared, cmd), minimum_agreement=4)
        full_point, outcome = votes[0]
        records.append({"id": f"native-{i}", "values": dict(zip(FIELDS, full_point[2:], strict=True)),
                        "outcome": outcome, "source": f"verified-json/{digest(cmd)}"})

    query = {field: 1 for field in FIELDS}
    assert request("POST", shared + "/forecast", {"values": query})["status"] == "abstained"
    revision = event(path, 0, "observe", records=records)
    assert request("POST", path + "/forecast", {"values": query})["status"] == "abstained"
    checks = []

    def verified_probe(values, current, worker):
        cmd = command(tuple(values[field] for field in FIELDS), scope, current)
        key = secrets.token_bytes(32)
        receipt, = execute(worker, key, [cmd])
        entry, = verified_observations([receipt], {worker: (key, worker)}, cmd)
        return entry[2], digest(receipt["body"])

    for index in range(2):
        plan = request("GET", path + "/probe")["probe"]
        if plan is None:
            break
        values = plan["values"]
        outcome, proof = verified_probe(values, revision, f"intervention-{index}")
        checks.append((f"revision-{revision}", values, outcome))
        revision = event(path, revision, "probe", values=values, outcome=outcome, source=f"verified-json/{proof}")
    relation = request("GET", path)["confirmed"]
    assert relation["operation"] == actual[0] and set(relation["fields"]) == {FIELDS[index] for index in actual[1]}
    target, values, outcome = checks[-1]
    first = request("POST", path + "/forecast", {"values": values})
    assert first["status"] == "predicted"
    revision = event(path, revision, "correct_probe", target=target, outcome=1 - outcome, source="intentional-test-error")
    wrong = request("POST", path + "/forecast", {"values": values})
    assert {**wrong, "revision": first["revision"]} != first
    measured, proof = verified_probe(values, revision, "correction-reread")
    assert measured == outcome
    revision = event(path, revision, "correct_probe", target=target, outcome=measured, source=f"verified-json/{proof}")
    assert request("POST", path + "/forecast", {"values": values}) == {**first, "revision": revision}
    return {"registeredWorkers": len(registry), "observations": len(records), "sharedObservations": 0,
            "sharedAbstained": True, "verifiedInterventions": len(checks), "relation": relation,
            "exactForecastRecovery": True, "ledgerRevision": revision}


def main():
    parser = argparse.ArgumentParser(description="Replay verified native JSON capture through the RTM product API.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    runtime = QwenRuntime(args.checkpoint)
    engine = MemoryEngine(proposal(), runtime)
    token = secrets.token_hex(32)
    with TemporaryDirectory(prefix="rtm-verified-api-") as folder:
        ledger = Ledger(Path(folder) / "test.sqlite3")
        with TestClient(create_app(ledger, engine, OperationalForecast(runtime), token.encode()),
                        headers={"Authorization": f"Bearer {token}"}) as client:
            trace = replay(client)
        audit = ledger.audit(engine.apply)
        assert audit == {"verified-provenance": trace["ledgerRevision"], "shared-provenance": 0}
    print(json.dumps({"run": 204, "model": runtime.identity, **trace, "audit": audit, "decision": "keep"}, indent=2))


if __name__ == "__main__":
    main()
