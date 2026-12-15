"""Verify measured composition by changing and restoring actual parser settings."""

import argparse
import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from rtm_competing_relation_probes import reverse_effects
from rtm_composed_measurement_relations import extrapolate
from rtm_measured_relation_conditions import actual, install, measure
from rtm_measured_relation_followup import METERS
from rtm_sparse_policy_transfer import CELLS, TARGETS

START = 50000
CASES = 48
CHANGES = tuple(axes for size in (1, 2, 3) for axes in combinations(range(3), size))


def capture(db, world, suffix):
    alternate = (world // 2) % 2 == 1
    meters = [measure(db, world, name) for name in METERS]
    labels = [[actual(db, world, kind, cell, 1, f"route-{world}-{suffix}-{kind}-{cell}", alternate=alternate)
               for cell in CELLS] for kind in TARGETS]
    return {"measurements": meters, "outcomes": labels}


def expected_changes(before, masks, axes, mode):
    return [bit ^ mode(name in masks[str(axis)] for axis in axes) for name, bit in zip(METERS, before, strict=True)]


def trial(db, world, masks):
    first = capture(db, world, "baseline")
    linked = first["measurements"][METERS.index("route_binding")] == 1
    changes = []
    for axes in CHANGES:
        expected_output = [list(reverse_effects(values, axes)) if linked else values for values in first["outcomes"]]
        expected_meter = expected_changes(first["measurements"], masks, axes, lambda bits: sum(bits) % 2)
        union_meter = expected_changes(first["measurements"], masks, axes, any)
        db.execute("SAVEPOINT intervention")
        try:
            db.execute("UPDATE routes SET flip_a = ?, flip_b = ?, flip_joint = ? WHERE world = ?",
                       (*[int(i in axes) for i in range(3)], world))
            seen = capture(db, world, "changed-" + "".join(map(str, axes)))
        finally:
            db.execute("ROLLBACK TO intervention")
            db.execute("RELEASE intervention")
        changes.append({"axes": axes, **seen, "expectedOutcomes": expected_output, "expectedMeasurements": expected_meter,
                        "unionMeasurements": union_meter})
    restored = capture(db, world, "restored")
    assert restored == first
    return {"world": world, "linked": linked, "alternateParsers": (world // 2) % 2 == 1, "baseline": first,
            "changes": changes, "restored": restored}


def evaluate(path, release):
    archived = path.read_bytes()
    report = json.loads(archived)
    assert report["run"] == 484 and report["accepted"]
    _, masks = extrapolate(report["jointCalibration"])
    worlds = range(START, START + CASES)
    with closing(sqlite3.connect(":memory:")) as db:
        install(db, worlds, family_of=lambda world: "persistent" if world % 2 == 0 else "independent")
        db.execute("UPDATE routes SET flip_a = 0, flip_b = 0, flip_joint = 0")
        db.commit()
        rows = [trial(db, world, masks) for world in worlds]
    experiments = [change for row in rows for change in row["changes"]]
    signatures = {tuple(change["expectedMeasurements"]) for change in rows[0]["changes"]}
    meter_ok = sum(change["measurements"] == change["expectedMeasurements"] for change in experiments)
    union_ok = sum(change["measurements"] == change["unionMeasurements"] for change in experiments)
    exact_outcomes = sum(change["outcomes"] == change["expectedOutcomes"] for change in experiments)
    detached_changed = sum(change["outcomes"] != row["baseline"]["outcomes"] for row in rows if not row["linked"]
                           for change in row["changes"])
    gates = {"exactMeasurements": meter_ok == len(experiments), "distinctNonzeroSignatures": len(signatures) == len(CHANGES),
             "exactOutcomes": exact_outcomes == len(experiments), "restored": all(row["baseline"] == row["restored"] for row in rows),
             "detachedUnaffected": detached_changed == 0}
    captures = len(rows) * (2 + len(CHANGES))
    return {"run": 487, "releaseCommit": release, "calibrationSha256": sha256(archived).hexdigest(), "learnedMasks": masks,
            "worlds": len(rows), "nativeCalls": captures * len(TARGETS) * len(CELLS), "instrumentCalls": captures * len(METERS),
            "settingInterventions": len(experiments), "matchingSensorVectors": meter_ok, "unionMatchingVectors": union_ok,
            "matchingOutcomeVectors": exact_outcomes, "detachedChanged": detached_changed,
            "gates": gates, "accepted": all(gates.values()), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-commit", required=True)
    parser.add_argument("--frozen-calibration", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.frozen_calibration, args.release_commit), separators=(",", ":"), sort_keys=True))
