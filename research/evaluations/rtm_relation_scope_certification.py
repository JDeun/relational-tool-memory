"""Test why a learned rule family needs an independent support guard."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

import torch

from rtm_hypothesis_transport_shift import mcp_result, openapi_result, payload, point_of
from rtm_relation_hypothesis_slots import HypothesisMemory, evidence_masks
from rtm_relation_role_training import truth
from rtm_schema_relation_projection import http_tool, mcp_tool, serve_mcp


GRID = (1, 3, 5, 7)


def protection(evidence, query):
    compatible = [mask for mask in range(16) if all(truth(mask, point) == actual for point, actual in evidence)]
    outcomes = {truth(mask, query) for mask in compatible}
    return next(iter(outcomes)) if len(outcomes) == 1 else None


def certify(model, evidence, query):
    _, supported = model.write(*evidence_masks(evidence))
    candidate = model.expected[supported[0], query].unique().tolist()
    original = int(candidate[0]) if len(candidate) == 1 else None
    confirmed = protection(evidence, query)
    return original, confirmed if confirmed == original else None


def domain_audit():
    count = 0
    for mask in range(16):
        for held in GRID:
            evidence = [(point, truth(mask, point)) for point in GRID if point != held]
            assert protection(evidence, held) is None
            assert protection([*evidence, (held, truth(mask, held))], held) == truth(mask, held)
            count += 1
    return count


@torch.no_grad()
def verify():
    model = HypothesisMemory().eval().requires_grad_(False)
    with TemporaryDirectory(prefix="rtm-hypothesis-348-") as folder:
        db = Path(folder) / "policy.sqlite3"
        cases = {protocol: [(mask, held, control) for control in (False, True)
                            for mask in ((3, 6) if control else (0, 15)) for held in GRID]
                 for protocol in ("openapi", "mcp")}
        cases = [(protocol, case) for protocol, rows in cases.items() for case in rows]
        with closing(sqlite3.connect(db)) as connection, connection:
            connection.execute("CREATE TABLE profile(name TEXT PRIMARY KEY, strict INTEGER, theme INTEGER)")
            connection.executemany("INSERT INTO profile VALUES (?, ?, ?)", [("view", 0, 7), ("edit", 1, 7)])
            connection.execute("CREATE TABLE policy(world INTEGER, route INTEGER, modifier INTEGER, capacity INTEGER)")
            connection.executemany("INSERT INTO policy VALUES (?, ?, ?, ?)", [
                (world, point // 4, point // 2 % 2, 1 if truth(mask, point) else 3)
                for world, (_, (mask, _, _)) in enumerate(cases) for point in GRID])
        rows, recovery = [], {}
        with http_tool(db, preview=openapi_result) as http, mcp_tool(db, entrypoint=__file__) as mcp:
            sources = {"openapi": http, "mcp": mcp}
            for world, (protocol, (mask, held, control)) in enumerate(cases):
                _, execute, measure, nested = sources[protocol]
                measurements = measure("policy")
                query = payload(world, held, nested, batch=23)
                assert point_of(query, measurements) == held and point_of(query, None) is None
                evidence = [(point, execute(payload(world, point, nested, batch=17)))
                            for point in GRID if point != held or control]
                original, guarded = certify(model, evidence, held)
                actual = execute(query)
                assert truth(mask, held) == actual
                rows.append({"transport": protocol, "positiveControl": control, "legacy": original,
                             "guarded": guarded, "actual": actual})
                if control and protocol not in recovery:
                    with closing(sqlite3.connect(db)) as connection, connection:
                        connection.execute("UPDATE policy SET capacity=? WHERE world=? AND route=? AND modifier=?",
                                           (3 if actual else 1, world, held // 4, held // 2 % 2))
                    changed = execute(payload(world, held, nested, batch=17))
                    assert changed != actual
                    inconsistent = [*evidence, (held, changed)]
                    stale = certify(model, inconsistent, held)[1]
                    restored = certify(model, inconsistent[:-1], held)[1]
                    assert stale is None and restored == actual
                    recovery[protocol] = True
    unseen = [row for row in rows if not row["positiveControl"]]
    positive = [row for row in rows if row["positiveControl"]]
    false = sum(row["guarded"] is not None and row["guarded"] != row["actual"] for row in rows)
    abstained = sum(row["guarded"] is None for row in unseen)
    correct = sum(row["guarded"] == row["actual"] for row in positive)
    passed = false == 0 and abstained == len(unseen) == 16 and correct == len(positive) == 16 and len(recovery) == 2
    return {"run": 348, "decision": "keep" if passed else "discard", "domainWitnesses": domain_audit(),
            "legacyFalseCertifications": sum(row["legacy"] is not None and row["legacy"] != row["actual"] for row in unseen),
            "guardedFalseCertifications": false, "knownCorrect": correct, "unsupportedAbstained": abstained,
            "conflictRecovery": recovery, "rows": rows, "approvedCustomerCases": 0}


if __name__ == "__main__":
    if "--stdio" in sys.argv:
        serve_mcp(Path(sys.argv[2]), execute=mcp_result)
    else:
        print(json.dumps(verify(), indent=2))
