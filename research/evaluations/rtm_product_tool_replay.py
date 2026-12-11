import argparse
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from starlette.testclient import TestClient

from rtm_protocol_transfer import TOOLS
from rtm_service.api import create_app
from rtm_service.ledger import Ledger
from rtm_service.memory import MemoryEngine
from rtm_service.model import QwenRuntime, proposal
from rtm_service.workflow import OperationalForecast

from learned_relation_proposals import table


FIELDS = [f"field{i}" for i in range(7)]
TOKEN = b"isolated-evaluation-token-unused-outside-test"


def replay(client, name, transport, make, inspect, purpose, descriptions):
    rng = Random(f"rtm/197/{name}")
    observed, truths, (hidden, *_) = table(7, 2, "and", rng, lambda _rule, _bits: 0)
    actual = truths[0]
    switch, = set(actual[1]) - {hidden}
    visible = [field for index, field in enumerate(FIELDS) if index != hidden]
    path = f"/v1/memories/{name}"
    headers = {"Authorization": "Bearer " + TOKEN.decode()}

    def request(method, suffix="", payload=None, status=200):
        response = client.request(method, path + suffix, headers=headers, json=payload)
        assert response.status_code == status, (name, method, suffix, response.status_code, response.text)
        return response.json()

    revision = request("PUT", payload={"fields": visible, "probe_fields": visible}, status=201)["revision"]

    def append(event, **payload):
        nonlocal revision
        reply = request("POST", "/events", {"type": event, "event_id": f"event-{revision}",
                        "expected_revision": revision, **payload}, status=201)
        revision = reply["revision"]

    def forecast(values):
        output = request("POST", "/forecast", {"values": values})
        assert output.pop("revision") == revision
        return output

    with transport() as connection:
        call, protocol = connection if name == "mcp-stdio" else (connection, None)
        records, measurements = [], {}
        for index, (bits, _) in enumerate(observed):
            record_id = f"observation-{index}"
            raw = make(bits[switch], bits[hidden], record_id)
            values = {field: bit for field, bit in zip(FIELDS, bits, strict=True) if field in visible}
            records.append({"id": record_id, "values": values, "outcome": call(raw), "source": f"{name}/{record_id}"})
            measurements[record_id] = inspect(raw)

        append("observe", records=records)
        assert forecast(records[0]["values"])["status"] == "abstained"
        options = [("other-a", descriptions[1]), ("measurement", descriptions[0]), ("other-b", descriptions[2])]
        ranking = request("POST", "/instruments", {"purpose": purpose, "instruments": [
            {"id": key, "description": text} for key, text in options]})
        assert ranking["ranked_instruments"][0] == "measurement", (name, ranking)
        append("instrument", field=FIELDS[hidden], probeable=False, measurements=measurements, source=f"{name}/native-input")

        checks = []
        for _ in range(2):
            probe = request("GET", "/probe")["probe"]
            if probe is None:
                break
            values = probe["values"]
            raw = make(values[FIELDS[switch]], values[FIELDS[hidden]], "intervention")
            outcome = call(raw)
            checks.append((f"event-{revision}", values, outcome))
            append("probe", values=values, outcome=outcome, source=f"{name}/intervention")
        expected = {"operation": actual[0], "fields": [FIELDS[index] for index in actual[1]]}
        state = request("GET")
        assert state["confirmed"]["operation"] == expected["operation"]
        assert set(state["confirmed"]["fields"]) == set(expected["fields"])

        target, values, outcome = checks[-1]
        expected_output = forecast(values)
        assert expected_output["status"] == "predicted"
        append("correct_probe", target=target, outcome=1 - outcome, source=f"{name}/correction-mismatch-test")
        assert forecast(values) != expected_output
        proof = call(make(values[FIELDS[switch]], values[FIELDS[hidden]], "replayed-intervention"))
        assert proof == outcome
        append("correct_probe", target=target, outcome=proof, source=f"{name}/replayed-intervention")
        assert forecast(values) == expected_output
    return {"nativeProtocol": protocol, "observations": len(records), "interventions": len(checks),
            "finalRevision": revision, "relation": expected, "probability": expected_output["probability"], "exactRepair": True}


def main():
    parser = argparse.ArgumentParser(description="Replay a live tool through the RTM 1.0 API and ledger.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    runtime = QwenRuntime(args.checkpoint)
    engine = MemoryEngine(proposal(), runtime)
    with TemporaryDirectory(prefix="rtm-product-replay-") as temporary:
        ledger = Ledger(Path(temporary) / "test.sqlite3")
        with TestClient(create_app(ledger, engine, OperationalForecast(runtime), TOKEN)) as client:
            traces = {name: replay(client, name, *config) for name, config in TOOLS.items()}
        assert ledger.audit(engine.apply) == {name: trace["finalRevision"] for name, trace in traces.items()}
    print(json.dumps({"run": 197, "model": runtime.identity, "tools": traces, "ledgerAudit": True}, indent=2))


if __name__ == "__main__":
    main()
