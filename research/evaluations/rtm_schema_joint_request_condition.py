"""Discover request conditions with new, signed OpenAPI and MCP interventions."""

import argparse
import json
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import rtm_grouped_memory_training as grouped
import rtm_schema_joint_readout as supplier
from rtm_joint_request_condition import candidate_partitions, decide, outcomes, replay
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_schema_versioned_execution import attempt_id

from rtm_model.discovery import measurements
from rtm_service.versioned_execution import request_identity

TRIALS = {"http": (188, 3, 2), "mcp": (8, 5, 0)}
REPLICAS = 8


def evaluate(role, case, adapter, reported_profile):
    _, rows, payloads = case
    _, snapshot, execute, _ = adapter
    requests, profiles, fields = {}, {}, {}
    for point, (row, payload) in enumerate(zip(rows, payloads, strict=True)):
        if not row["bad"]:
            continue
        unrelated = (row["batch"] + supplier.CUBE_ALIASES[role].index(row["profile"])) % 3
        if role == "http":
            payload["shipment"]["class"] = unrelated
        else:
            payload["family"] = unrelated
        query = {"payload": payload, "context": {}}
        packet = snapshot(query)
        assert packet["policy_version"] == supplier.VERSION
        profiles[point] = sum(packet["measurements"][name] << bit
                              for bit, name in enumerate(reversed(supplier.CUBE_CHANNELS[role])))
        fields[point] = {field: value for field, value in measurements(payload) if field[0] == "value"}
        requests[point] = query

    transaction = 0

    def observe(point):
        nonlocal transaction
        transaction += 1
        attempt = attempt_id(f"request-condition-{role}", transaction)
        receipt = execute(requests[point], supplier.VERSION, attempt)
        assert receipt["status"] == "completed" and receipt["attempt"] == attempt
        assert receipt["request_sha256"] == request_identity(requests[point]["payload"], {})
        assert receipt["policy_version"] == supplier.VERSION and receipt["scope"] == supplier.SCOPES[role]
        return receipt

    original = {point for point in profiles if rows[point]["batch"] == 0}
    reported = next(point for point, profile in profiles.items()
                    if rows[point]["batch"] == REPLICAS - 1 and profile == reported_profile)
    seed_receipts = {point: observe(point) for point in sorted(original | {reported})}
    initial = {point: receipt["outcome"] for point, receipt in seed_receipts.items()}
    assert initial[reported] != next(initial[point] for point in original if profiles[point] == reported_profile)
    candidates = tuple(candidate_partitions(fields))
    probes, state = replay(candidates, profiles, initial, observe)
    held = sorted(profiles.keys() - initial.keys() - {probe["point"] for probe in probes})
    forecasts = {point: decide(outcomes(state, profiles[point], point)) for point in held}
    seal = sha256(supplier.canonical(forecasts).encode()).hexdigest()
    results = {point: observe(point) for point in held}
    assert seal == sha256(supplier.canonical(forecasts).encode()).hexdigest()
    report = {"candidates": len(candidates), "selected": [], "start": seed_receipts, "probes": probes,
              "forecastDigest": seal, "held": [{"point": point, "request": requests[point], "profile": profiles[point],
                                               "forecast": forecasts[point], "receipt": results[point]} for point in held]}
    for selected, tables, count in state:
        report["selected"].append({"field": selected.field, "threshold": selected.threshold, "assignments": count,
                                   "tables": [sum(value << profile for profile, value in table.items()) for table in tables]})
    return report


def run():
    with TemporaryDirectory(prefix="rtm-joint-request-conditions-") as folder, ExitStack() as stack:
        scopes = {}
        for role, (mask, cut, variant) in TRIALS.items():
            database = Path(folder) / f"{role}.sqlite"
            supplier.initialize_provider(database, mask=mask)
            if role == "http":
                transport = stack.enter_context(persistent_http_tool(
                    publication=supplier.PROTOCOL_API, endpoint=supplier.ENDPOINT,
                    provider=partial(supplier.provider, database, role, cube=True, request_condition=(cut, variant))))
            else:
                transport = stack.enter_context(grouped.mcp_tool(
                    supplier.__file__, arguments=(str(database), "--cube", "--request-condition", str(cut), str(variant)),
                    structured=True))
            case, schema = supplier.declaration(role, cube=True, replicas=REPLICAS)
            adapter, signatures = supplier.provider_adapter(role, schema, transport, cube=True)
            result = evaluate(role, case, adapter, variant)
            held = result["held"]
            sides = [sum(case[1][row["point"]]["batch"] < cut for row in held),
                     sum(case[1][row["point"]]["batch"] >= cut for row in held)]
            selection = result["selected"]
            expected_field = ("value", "tests", "serial") if role == "http" else ("value", "batch", "sequence")
            accepted = (selection == [{"field": expected_field, "threshold": cut, "assignments": 1,
                                       "tables": [mask ^ (1 << variant), mask]}]
                        and min(sides) >= 12 and all(row["forecast"] == row["receipt"]["outcome"] for row in held))
            assert len(signatures) == len(result["start"]) + len(result["probes"]) + len(held)
            result.update(accepted=accepted, heldByCondition=sides, verifiedSignatures=len(signatures))
            scopes[role] = result
    return {"run": 637, "suppliers": scopes, "accepted": all(scope["accepted"] for scope in scopes.values())}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--release", required=True)
    options = cli.parse_args()
    report = run()
    report["release"] = options.release
    print(json.dumps(report, indent=2, sort_keys=True))
