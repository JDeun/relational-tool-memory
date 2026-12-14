"""Measure the extra recovery audit cost on growing durable schema journals."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from rtm_model.schema_manifest import load_cases
from rtm_recovery_prefix_replay import SCOPE, digest, receipt
from rtm_service.__main__ import open_schema_journal


SIZES = (16, 64, 256)
REPEATS = 5


def grow(journal, evidence, first_revision, additions, rotating):
    started = perf_counter()
    revision = first_revision
    for addition in range(0, additions, 2 if rotating else 1):
        identity = f"recovery-load-{revision}"
        revision, created = journal.append(SCOPE, {**evidence, "expected_revision": revision, "event_id": identity})
        assert created
        if rotating:
            retraction = {key: value for key, value in evidence.items() if key not in {"point", "rejected"}}
            revision, created = journal.append(SCOPE, {**retraction, "expected_revision": revision, "type": "retract",
                                                       "event_id": f"recovery-retire-{revision}", "target": identity})
            assert created
    assert revision == first_revision+additions
    return revision, perf_counter()-started


def timed(journal, *, anchored):
    started = perf_counter()
    revision, checkpoint = journal.audit(prefix_revisions={}) if anchored else (journal.audit(), None)
    return perf_counter()-started, revision, checkpoint


def profile(journal, revision):
    pairings, previous = [], None
    for repeat in range(REPEATS):
        order = (False, True) if repeat % 2 == 0 else (True, False)
        data = {anchored: timed(journal, anchored=anchored) for anchored in order}
        plain, after_plain, _ = data[False]
        prefix, after_prefix, checkpoint = data[True]
        assert after_plain == after_prefix and after_plain[SCOPE] == revision
        assert all(checkpoint[name]["revision"] == rev for name, rev in after_prefix.items())
        assert previous is None or checkpoint == previous
        previous = checkpoint
        pairings.append({"revisionsOnlySeconds": plain, "anchoredSeconds": prefix})
    baseline = median(pair["revisionsOnlySeconds"] for pair in pairings)
    anchored = median(pair["anchoredSeconds"] for pair in pairings)
    delta = median(pair["anchoredSeconds"]-pair["revisionsOnlySeconds"] for pair in pairings)
    return {"revisionsOnlyMedianSeconds": baseline, "anchoredMedianSeconds": anchored, "pairedMedianDeltaSeconds": delta,
            "medianBudgetSeconds": max(0.075, 0.10*baseline), "repeats": pairings}


def run(args):
    witness = json.loads((args.evidence / "witness.json").read_bytes())
    assert {name: digest(args.evidence / name) for name in witness["digests"]} == witness["digests"]
    assert digest(args.weights) == witness["weights"]
    filename = args.evidence / "older.sqlite3"
    cases = load_cases(args.evidence / "manifest.json", args.checkpoint, args.weights)
    first_revision = witness["revisions"]["old"][SCOPE]
    _, evidence = receipt(filename, SCOPE, 1)
    assert evidence["type"] == "observe"
    rows = []
    with TemporaryDirectory(prefix="rtm-recovery-prefix-cost-") as temporary:
        for rotating in (False, True):
            path = Path(temporary) / f"recovery-{rotating}.sqlite3"
            copyfile(filename, path)
            journal = open_schema_journal(path, cases, None)
            latest = first_revision
            for size in SIZES:
                latest, elapsed = grow(journal, evidence, latest, size-(latest-first_revision), rotating)
                rows.append({"workload": "rotate-evidence" if rotating else "retain-evidence",
                             "extraEvents": size, "revision": latest, "growthSeconds": elapsed,
                             **profile(journal, latest)})
    return {"run": 418, "accepted": all(row["pairedMedianDeltaSeconds"] <= row["medianBudgetSeconds"] and
                                       row["anchoredMedianSeconds"] <= 30 for row in rows),
            "scopes": rows, "approvedCustomerCases": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), indent=2))
