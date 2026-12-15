"""Regress public multilingual chat with verified three-role scopes active."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from functools import partial
from math import ceil
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory
from time import monotonic

import rtm_grouped_memory_training as grouped
import rtm_schema_joint_readout as supplier
from rtm_grounded_conversations import backend_relay, check_model, prepare
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_multilingual_execution_status import DEFAULT_DIGEST, DEFAULT_MODEL
from rtm_schema_joint_grid_challenge import CHALLENGE, ROLES, seed_and_plan
from rtm_schema_joint_rollover import AdaptiveTrial
from rtm_schema_release import serve
from rtm_service.ledger import Ledger
from rtm_workflow_general_isolation import general_queries, sample


def frozen_forecasts(arm):
    held = sorted(set(range(len(arm.rows))) - arm.touched)
    active = [point for point in held if arm.rows[point]["bad"]]
    points = sorted(active, key=lambda point: (point % 12, point // 12))[:12]
    forecasts = supplier.read_all(arm, points)
    assert len(forecasts) == 12
    outcomes = {point: arm.execute_point(point) for point in points}
    assert set(outcomes.values()) == {0, 1}
    assert all(reply["status"] == "tentative" and set(reply["instruments"]) == set(arm.channels)
               and (reply["probability"] >= .5) == bool(outcomes[point]) for point, reply in forecasts.items())
    return forecasts


def run(checkpoint, weights, dataset, release):
    datasets = sample(dataset)
    check_model()
    with TemporaryDirectory(prefix="rtm-three-role-chat-") as folder, backend_relay() as (port, offline), ExitStack() as resources:
        root = Path(folder)
        databases = {role: root / f"{role}.sqlite" for role in ROLES}
        for role, database in databases.items():
            supplier.initialize_provider(database, mask=CHALLENGE[role])
        endpoints = {
            "http": resources.enter_context(persistent_http_tool(
                publication=supplier.PROTOCOL_API, endpoint=supplier.ENDPOINT,
                provider=partial(supplier.provider, databases["http"], "http", cube=True))),
            "mcp": resources.enter_context(grouped.mcp_tool(
                supplier.__file__, arguments=(str(databases["mcp"]), "--cube"), structured=True)),
        }
        cases = {role: supplier.declaration(role, cube=True) for role in ROLES}
        for case, _ in cases.values():
            case[0].update(adaptive_joint_probes=True, require_complete_joint_grid=True, three_role_joint_readout=True)
        clients = {role: supplier.provider_adapter(role, schema, endpoints[role], cube=True)
                   for role, (_, schema) in cases.items()}
        viewer, executor = token_hex(24), token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        manifest, database = root / "scopes.json", root / "ledger.sqlite"
        manifest.write_text(json.dumps({"scopes": [case[0] for case, _ in cases.values()]}))
        options = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest),
                   "--chat-model", DEFAULT_MODEL, "--chat-digest", DEFAULT_DIGEST, "--chat-port", str(port),
                   *(part for scope in supplier.SCOPES.values() for part in ("--versioned-execution-scope", scope)))
        with serve(root, options, database, viewer, executor, startup_timeout=280) as (_, read, write):
            read.timeout = 60
            prepared = prepare(read, write)
            write.timeout = 60
            started_qualification = monotonic()
            arms = {role: AdaptiveTrial(read, write, clients[role][0], case) for role, (case, _) in cases.items()}
            for role, arm in arms.items():
                seed_and_plan(arm, role)
            expected = {role: frozen_forecasts(arm) for role, arm in arms.items()}
            qualification_seconds = monotonic() - started_qualification
            ledger = Ledger(database)
            snapshots = {role: ledger.get(arm.name) for role, arm in arms.items()}
            verified = {role: len(receipts) for role, (_, receipts) in clients.items()}
            rows = general_queries(read, datasets)
            assert all(supplier.read_all(arm, expected[role]) == expected[role] for role, arm in arms.items())
            offline.set()
            status, _ = read.request("POST", "/v2/chat", {"messages": [{"role": "user", "content": "Hello"}]})
            assert status == 503
            assert all(supplier.read_all(arm, expected[role]) == expected[role] for role, arm in arms.items())
            assert all(ledger.get(arm.name) == snapshots[role] for role, arm in arms.items())
            executions = sum(len(receipts) - verified[role] for role, (_, receipts) in clients.items())
            assert executions == 0
    correct = Counter(row["language"] for row in rows if row["correct"])
    agreement = sum(row["choice"] == row["direct"] for row in rows)
    p95 = sorted(row["seconds"] for row in rows)[ceil(.95 * len(rows)) - 1]
    return {"run": 632, "release": release, "accepted": len(rows) == agreement == 32 and sum(correct.values()) >= 24
            and len(correct) == 4 and min(correct.values()) >= 5 and p95 <= 15,
            "exactDirectAgreement": agreement, "rows": rows, "correctByLanguage": dict(correct), "p95Seconds": p95,
            "providerExecutionsFromChat": executions, "journalsUnchanged": True, "backendPrepared": prepared,
            "scopeQualificationSeconds": qualification_seconds,
            "forecastsVerifiedDuringChatOutage": sum(len(forecasts) for forecasts in expected.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--release", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.dataset, args.release), indent=2, sort_keys=True))
