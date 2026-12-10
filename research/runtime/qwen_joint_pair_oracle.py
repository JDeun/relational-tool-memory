import argparse
from hashlib import sha256
from itertools import groupby
import json
from math import fsum
from pathlib import Path
import sys
from time import monotonic

from qwen_joint_pair import examples, held_comparisons, teacher
from two_mode_factorized import verify_or_print


def monotone_floor(value, target):
    blocks = []
    pairs = sorted(zip(value, target, strict=True))
    for _, group in groupby(pairs, key=lambda pair: pair[0]):
        probabilities = [p for _, p in group]
        blocks.append((len(probabilities), fsum(probabilities), fsum(p * p for p in probabilities)))
        while len(blocks) > 1:
            count, total, _ = blocks[-2]
            next_count, next_total, _ = blocks[-1]
            if total * next_count <= next_total * count:
                break
            first, second = blocks[-2:]
            blocks[-2:] = [tuple(a + b for a, b in zip(first, second, strict=True))]
    return 2 * fsum(max(0.0, squares - total * total / size) for size, total, squares in blocks) / len(pairs)


def audit(fixture, record):
    assert record["run"] == "146" and record["status"] == "incomplete"
    report = record["stages"][1]["data"]
    assert report["passed"] and report["errors"] == {
        arm: {"odds": 0, "probability": 0} for arm in ("addressed", "table")}
    reports = report["reports"]
    rows = held_comparisons(reports, fixture)
    diagnostics = []
    for i, cohort in enumerate(fixture["held"]):
        expected = teacher(examples(cohort["profiles"])).tolist()
        for j, wording in enumerate(reports["addressed"]):
            fixed = rows[2 * i + j]
            raw = [value - wording["anchor"][index % 2]
                   for index, value in enumerate(wording["cohorts"][i]["clean"])]
            shared = monotone_floor(raw, expected)
            split = (monotone_floor(raw[::2], expected[::2]) + monotone_floor(raw[1::2], expected[1::2])) / 2
            ceiling = fixed["excessBrier"]["table"]
            assert split <= shared + 1e-12 and shared <= fixed["excessBrier"]["addressed"] + 1e-12
            diagnostics.append({"n": fixed["n"], "wording": fixed["wording"], "addressedExcess": fixed["excessBrier"]["addressed"],
                                "sharedMonotoneFloor": shared, "cueMonotoneFloor": split,
                                "fullTableExcess": ceiling, "potentialGainAtLeast001": ceiling >= 0.01})
    maximum_wins = sum(row["potentialGainAtLeast001"] for row in diagnostics)
    required = record["internalComparison"]["requiredWins"]
    return {"maxPossibleWins": maximum_wins, "requiredWins": required, "oracleExcluded": maximum_wins < required,
            "rows": diagnostics}


def main():
    started = monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    assert abs(monotone_floor([-1, 1], [0.8, 0.2]) - 0.18) <= 1e-12
    assert monotone_floor([-1, 1], [0, 1]) == 0
    record_raw = (Path(__file__).resolve().parents[1] / "results" / "rtm-autoresearch-146.json").read_bytes()
    raw = sys.stdin.buffer.read()
    fixture, record = json.loads(raw), json.loads(record_raw)
    digest = sha256(raw).hexdigest()
    assert digest == record["fixtureDigest"]
    result = {"run": "147", "fixtureDigest": digest, "replayDigest": sha256(record_raw).hexdigest(), **audit(fixture, record)}
    assert monotonic() - started <= 30
    verify_or_print(result, args.verify)


if __name__ == "__main__":
    main()
