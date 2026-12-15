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
from rtm_schema_conditional_forecast import TRIALS as CONDITIONAL_TRIALS
from rtm_schema_conditional_forecast import qualify as qualify_condition
from rtm_schema_context_condition import TRIALS as CONTEXT_TRIALS, ContextTrial
from rtm_schema_joint_grid_challenge import CHALLENGE, ROLES, seed_and_plan
from rtm_schema_joint_rollover import AdaptiveTrial
from rtm_schema_release import serve
from rtm_schema_versioned_execution import attempt_id
from rtm_versioned_forecast_conversation import HISTORY, PREVIEWS, messages
from rtm_workflow_general_isolation import general_queries, sample

from rtm_service.ledger import Ledger


CONTEXT_CUTS = {"http": 7, "mcp": 8}


def supplier_case(role, *, replicas, context_conditions):
    case, schema = supplier.declaration(role, cube=True, replicas=replicas, context_condition=context_conditions)
    if not context_conditions:
        return case, schema
    definition, rows, payloads = case
    keep = [index for index, row in enumerate(rows) if row["bad"] or row["batch"] == 0]
    definition["points"] = [definition["points"][index] for index in keep]
    return (definition, [rows[index] for index in keep], [payloads[index] for index in keep]), schema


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


def boundaries(arm, result, cut, *, context_conditions=False):
    actuals = result["actuals"]
    pairs = ((low, high) for low, first in actuals.items() for high, second in actuals.items()
             if arm.rows[low]["batch"] < cut <= arm.rows[high]["batch"] and first != second
             and arm.rows[low]["profile"] == arm.rows[high]["profile"]
             and (not context_conditions or arm.payloads[low] == arm.payloads[high]))
    points = next(pairs, None)
    assert points is not None, (arm.name, cut, "No matching held request pair changes outcome at the boundary")
    return points


def conditional_chat(arm, result, points, *, context_conditions=False):
    rows = []
    for language, prompts in PREVIEWS.items():
        prior = HISTORY[language]["earlier"]
        for side, point in enumerate(points):
            snapshot = {"attempt": attempt_id(arm.name, f"chat-{language}", point),
                        "policy_version": arm.policy, "forecast": arm.query(point)}
            status, expected = arm.request("POST", "versioned-forecast", snapshot)
            assert status == 200 and expected["status"] == "tentative"
            assert expected["probability"] == result["forecasts"][point]["probability"]
            query = {"scope": arm.name, "language": language, "snapshot": snapshot,
                     "messages": messages(prompts[side], prior)}
            code, reply = arm.writes.request("POST", "/v2/chat/versioned-forecast", query)
            assert code == 200 and "outcome" not in reply
            exact = (reply["status"] == "completed" and reply["forecast"] == expected
                     and str(expected["probability"]) in reply["content"])
            row = {"language": language, "case": "current", "point": point, "side": side,
                   "correct": exact, "response": reply, "expected": expected}
            if context_conditions:
                row["query"] = snapshot["forecast"]
            rows.append(row)

        historical = {**query, "messages": messages(HISTORY[language]["historical"][1], prior)}
        code, reply = arm.writes.request("POST", "/v2/chat/versioned-forecast", historical)
        assert code == 200 and "outcome" not in reply
        rows.append({"language": language, "case": "past", "correct": reply == {
            "status": "abstained", "content": None, "forecast": None}, "response": reply})

        retired = {**query, "snapshot": {**snapshot, "policy_version": "retired-fixture-version"}}
        code, reply = arm.writes.request("POST", "/v2/chat/versioned-forecast", retired)
        assert code == 200 and "outcome" not in reply
        expected = {"attempt": snapshot["attempt"], "policy_version": retired["snapshot"]["policy_version"],
                    "revision": arm.revision, "status": "abstained"}
        rows.append({"language": language, "case": "retired", "correct": reply["status"] == "abstained"
                     and reply["forecast"] == expected, "response": reply})
    return rows, query


def run(checkpoint, weights, dataset, release, *, request_conditions=False, context_conditions=False):
    conditions = ({role: (mask, CONTEXT_CUTS[role], flip, list(supplier.CONTEXT_PATHS[role]))
                   for role, (mask, _, flip) in CONTEXT_TRIALS.items()}
                  if context_conditions else CONDITIONAL_TRIALS if request_conditions else {})
    trial_type = ContextTrial if context_conditions else AdaptiveTrial
    replicas = 15 if context_conditions else 8 if request_conditions else 6
    datasets = sample(dataset)
    check_model()
    with TemporaryDirectory(prefix="rtm-three-role-chat-") as folder, backend_relay() as (port, offline), ExitStack() as resources:
        root = Path(folder)
        databases = {role: root / f"{role}.sqlite" for role in ROLES}
        for role, database in databases.items():
            mask = conditions[role][0] if conditions else CHALLENGE[role]
            supplier.initialize_provider(database, mask=mask)
        http_condition = conditions["http"][1:3] if conditions else None
        mcp_args = (str(databases["mcp"]), "--cube")
        if conditions:
            mcp_args += ("--request-condition", *map(str, conditions["mcp"][1:3]))
        if context_conditions:
            mcp_args += ("--context-condition",)
        endpoints = {
            "http": resources.enter_context(persistent_http_tool(
                publication=supplier.PROTOCOL_API, endpoint=supplier.ENDPOINT,
                provider=partial(supplier.provider, databases["http"], "http", cube=True,
                                 request_condition=http_condition, context_condition=context_conditions))),
            "mcp": resources.enter_context(grouped.mcp_tool(
                supplier.__file__, arguments=mcp_args, structured=True)),
        }
        cases = {role: supplier_case(role, replicas=replicas, context_conditions=context_conditions) for role in ROLES}
        for case, _ in cases.values():
            case[0].update(adaptive_joint_probes=True, require_complete_joint_grid=True, three_role_joint_readout=True)
            if conditions:
                case[0]["discover_request_condition"] = True
            if context_conditions:
                case[0]["prioritize_condition_contrasts"] = True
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
            write.timeout = 60
            started_qualification = monotonic()
            arms = {role: trial_type(read, write, clients[role][0], case) for role, (case, _) in cases.items()}
            qualified = {}
            for role, arm in arms.items():
                if conditions:
                    _, cut, _, field = conditions[role]
                    qualified[role] = qualify_condition(arm, role, cut, field, context_condition=context_conditions)
                else:
                    seed_and_plan(arm, role)
                    qualified[role] = {"forecasts": frozen_forecasts(arm)}
            expected = {role: trial["forecasts"] for role, trial in qualified.items()}
            pairs = {role: boundaries(arm, qualified[role], conditions[role][1], context_conditions=context_conditions)
                     for role, arm in arms.items()} if conditions else {}
            qualification_seconds = monotonic() - started_qualification
            ledger = Ledger(database)
            snapshots = {role: ledger.get(arm.name) for role, arm in arms.items()}
            verified = {role: len(receipts) for role, (_, receipts) in clients.items()}
            prepared = prepare(read, write)
            rows = general_queries(read, datasets)
            scoped = {}
            if conditions:
                for role, arm in arms.items():
                    scoped[role], last_chat_query = conditional_chat(arm, qualified[role], pairs[role],
                                                                    context_conditions=context_conditions)
            assert all(supplier.read_all(arm, expected[role]) == expected[role] for role, arm in arms.items())
            offline.set()
            status, _ = read.request("POST", "/v2/chat", {"messages": [{"role": "user", "content": "Hello"}]})
            assert status == 503
            if conditions:
                assert write.request("POST", "/v2/chat/versioned-forecast", last_chat_query)[0] == 503
            assert all(supplier.read_all(arm, expected[role]) == expected[role] for role, arm in arms.items())
            assert all(ledger.get(arm.name) == snapshots[role] for role, arm in arms.items())
            executions = sum(len(receipts) - verified[role] for role, (_, receipts) in clients.items())
            assert executions == 0
    correct = Counter(row["language"] for row in rows if row["correct"])
    agreement = sum(row["choice"] == row["direct"] for row in rows)
    p95 = sorted(row["seconds"] for row in rows)[ceil(.95 * len(rows)) - 1]
    report = {"run": 647 if context_conditions else 641 if request_conditions else 632, "release": release,
            "accepted": len(rows) == agreement == 32 and sum(correct.values()) >= 24
            and len(correct) == 4 and min(correct.values()) >= 5 and p95 <= 15,
            "exactDirectAgreement": agreement, "rows": rows, "correctByLanguage": dict(correct), "p95Seconds": p95,
            "providerExecutionsFromChat": executions, "journalsUnchanged": True, "backendPrepared": prepared,
            "scopeQualificationSeconds": qualification_seconds,
            "forecastsVerifiedDuringChatOutage": sum(len(forecasts) for forecasts in expected.values())}
    if conditions:
        report["conditionalChat"] = scoped
        report["conditionalChatUnavailableStatus"] = 503
        report["accepted"] &= all(row["correct"] for cases in scoped.values() for row in cases)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--release", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--request-conditions", action="store_true")
    mode.add_argument("--context-conditions", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint, args.weights, args.dataset, args.release,
                         request_conditions=args.request_conditions, context_conditions=args.context_conditions),
                     indent=2, sort_keys=True))
