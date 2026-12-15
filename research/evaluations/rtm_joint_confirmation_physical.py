"""Exercise exact role-confirmation schedules against signed OpenAPI and MCP executions."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sqlite3
from tempfile import TemporaryDirectory

import rtm_grouped_memory_training as grouped
import rtm_schema_joint_readout as supplier
from rtm_joint_confirmation_cost import INITIAL, PRIOR, PROFILES, SUPPORTED, contrasts, planner
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_service.ledger import canonical
from rtm_service.versioned_execution import request_identity, valid_execution_receipt

RUN = 625
STRATEGIES = ("joint", "fixed", "identify")


def read(call, role, version, strategy, phase, point, sequence, payload):
    attempt = sha256(f"rtm/{RUN}/{role}/{version}/{strategy}/{phase}/{point}/{sequence}".encode()).hexdigest()
    packet = call({"operation": "execute", "version": version, "attempt": attempt, "payload": payload})
    receipt = packet["receipt"]
    supplier.signer(role).public_key().verify(bytes.fromhex(packet["signature"]), canonical(receipt).encode())
    assert valid_execution_receipt(receipt)
    assert receipt["attempt"] == attempt and receipt["scope"] == supplier.SCOPES[role]
    assert receipt["policy_version"] == version and receipt["request_sha256"] == request_identity(payload, {})
    return {"point": point, "packet": packet}


def outcome(row):
    return row["packet"]["receipt"]["outcome"]


def forecast(call, role, version, strategy, select, payloads):
    known = INITIAL[role]
    observations = [read(call, role, version, strategy, "initial", point, position, payloads[point])
                    for position, point in enumerate(point for point in PROFILES if known & (1 << point))]
    values = sum(outcome(row) << row["point"] for row in observations)
    witnesses = 0
    actions = []
    while (point := select(known, values, witnesses)[1]) is not None:
        bit = 1 << point
        assert not witnesses & bit
        row = read(call, role, version, strategy, "intervention", point, len(actions), payloads[point])
        flag = outcome(row) << point
        assert not known & bit or values & bit == flag
        known |= bit
        values |= flag
        witnesses |= bit
        actions.append(row)
    remaining = tuple(mask for mask in PRIOR if mask & known == values)
    confirmed = all(contrasts(known, values, witnesses))
    proposed = remaining[0] if len(remaining) == 1 and remaining[0] in SUPPORTED else None
    publish = proposed is not None and (strategy == "identify" or confirmed)
    decision = {"mask": proposed if publish else None, "bothRolesConfirmed": confirmed,
                "remainingMasks": remaining, "approvalReads": observations, "interventions": actions}
    seal = sha256(canonical(decision).encode()).hexdigest()
    return decision, seal


def evaluate_policy(call, role, version, fixture_mask, plans, payloads):
    forecasts = {name: forecast(call, role, version, name, plans[name], payloads) for name in STRATEGIES}
    held = [read(call, role, version, "scoring", "sealed-holdout", point, point, payloads[point]) for point in PROFILES]
    truth = sum(outcome(row) << row["point"] for row in held)
    assert truth == fixture_mask
    comparisons = {}
    for strategy, (decision, seal) in forecasts.items():
        assert seal == sha256(canonical(decision).encode()).hexdigest()
        predicted = decision["mask"]
        passed = ((truth in SUPPORTED and predicted == truth and decision["bothRolesConfirmed"])
                  or (truth not in SUPPORTED and predicted is None))
        if strategy in ("joint", "fixed"):
            assert passed, (role, truth, strategy, decision)
        comparisons[strategy] = {**decision, "seal": seal, "passed": passed,
                                 "unsupportedPublication": predicted is not None and not decision["bothRolesConfirmed"]}
    return {"policyVersion": version, "actualMask": truth, "methods": comparisons, "heldReceipts": held}


def summarize(policies):
    summary = {}
    for strategy in STRATEGIES:
        trials = [entry["methods"][strategy] for entry in policies]
        launch = sum(len(entry["approvalReads"]) for entry in trials)
        actions = sum(len(entry["interventions"]) for entry in trials)
        weighted = sum(float(PRIOR[policy["actualMask"]]) * len(policy["methods"][strategy]["interventions"])
                       for policy in policies)
        summary[strategy] = {"initialReads": launch, "interventions": actions, "meanCallsUnderFrozenPrior": weighted,
                             "certifiedOrAbstainedCorrectly": sum(entry["passed"] for entry in trials),
                             "unsupportedPublications": sum(entry["unsupportedPublication"] for entry in trials),
                             "interventionHistogram": dict(Counter(len(entry["interventions"]) for entry in trials))}
    held = sum(len(policy["heldReceipts"]) for policy in policies)
    physical = held + sum(counts["initialReads"] + counts["interventions"] for counts in summary.values())
    saving = 1 - summary["joint"]["interventions"] / summary["fixed"]["interventions"]
    return {"policies": len(policies), "heldEvaluationCalls": held, "physicalCalls": physical, "methods": summary,
            "adaptiveCallReduction": saving, "accepted": saving >= .20}


def run():
    plans = {name: planner(PRIOR, name) for name in STRATEGIES}
    with TemporaryDirectory(prefix="rtm-policy-confirmation-") as folder, ExitStack() as resources:
        root = Path(folder)
        databases = {role: root / f"{role}.sqlite" for role in INITIAL}
        for path in databases.values():
            supplier.initialize_provider(path)
        calls = {"http": resources.enter_context(persistent_http_tool(publication=supplier.PROTOCOL_API, endpoint=supplier.ENDPOINT,
                                                   provider=partial(supplier.provider, databases["http"], "http"))),
                 "mcp": resources.enter_context(grouped.mcp_tool(supplier.__file__, arguments=(str(databases["mcp"]),), structured=True))}
        cases = {}
        reports = {}
        for role, call in calls.items():
            _, _, registered = supplier.declaration(role)[0]
            payloads = {point: registered[12 * point + 6] for point in PROFILES}
            order = sorted(PRIOR)
            Random(f"rtm/{RUN}/{role}/physical-order").shuffle(order)
            cases[role] = []
            for trial, fixture_mask in enumerate(order):
                version = sha256(f"rtm/{RUN}/policy/{role}/{trial}".encode()).hexdigest()[:20]
                with closing(sqlite3.connect(databases[role])) as db, db:
                    db.execute("UPDATE policy SET version = ?, mask = ?", (version, fixture_mask))
                cases[role].append(evaluate_policy(call, role, version, fixture_mask, plans, payloads))
            reports[role] = summarize(cases[role])
            with closing(sqlite3.connect(databases[role])) as db:
                stored, = db.execute("SELECT count(*) FROM attempts").fetchone()
            assert stored == reports[role]["physicalCalls"]
        return {"run": RUN, "comparisonAccepted": all(report["accepted"] for report in reports.values()),
                "reports": reports, "physicalRecords": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.parse_args()
    print(json.dumps(run(), sort_keys=True, indent=2))
