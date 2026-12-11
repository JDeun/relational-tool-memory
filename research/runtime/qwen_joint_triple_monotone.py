import argparse
from bisect import bisect_right
from hashlib import sha256
from itertools import groupby
import json
from math import fsum, isfinite
from pathlib import Path
from time import monotonic

from qwen_joint_pair_oracle import monotone_floor
from qwen_joint_triple_readout import CALIBRATION, CONTEXTS, POINTS, QUESTIONS, STATES
from qwen_joint_triple_text_control import ARMS, TEXT, point_sets
from qwen_joint_triple_transfer import RESULTS, TOOLS, observe
from two_mode_factorized import verify_or_print


def monotone_curve(scores, targets):
    knots, blocks = [], []
    ordered = sorted(zip(scores, targets, strict=True))
    assert ordered and all(isfinite(score) and 0 <= target <= 1 for score, target in ordered)
    for score, group in groupby(ordered, key=lambda row: row[0]):
        values = [target for _, target in group]
        knots.append(score)
        blocks.append((len(knots), fsum(values), len(values)))
        while len(blocks) > 1:
            _, left_total, left_count = blocks[-2]
            end, right_total, right_count = blocks[-1]
            if left_total * right_count <= right_total * left_count:
                break
            blocks[-2:] = [(end, left_total + right_total, left_count + right_count)]
    values = []
    for end, total, count in blocks:
        values.extend([total / count] * (end - len(values)))
    assert len(knots) == len(values)
    return knots, values


def interpolate(curve, score):
    knots, values = curve
    right = bisect_right(knots, score)
    if right == 0:
        return values[0]
    if right == len(knots):
        return values[-1]
    left = right - 1
    distance = (score - knots[left]) / (knots[right] - knots[left])
    return values[left] + distance * (values[right] - values[left])


def fit_curves(report, historical, points):
    held = {arm: [dict(zip(keys, (odds for odds, _ in observations), strict=True)) for keys, observations in
                   zip(by_a, report[arm], strict=True)] for arm, by_a in zip(ARMS, points, strict=True)}
    reference = [dict(zip(((b, p) for p in POINTS for b in (0, 1)), odds, strict=True))
                 for odds in historical["oddsByLeft"]]
    fits = {arm: {(a, b): monotone_curve(
        [(reference[a] if arm == "addressed" else held[arm][a])[b, p] for p in CALIBRATION],
        CALIBRATION) for a, b in CONTEXTS} for arm in ARMS}
    return held, fits


def evaluate(record, calibrated, evidence):
    points, rows = point_sets(evidence), []
    for question, report, previous in zip(QUESTIONS, record["reports"], calibrated["reports"], strict=True):
        held, fits = fit_curves(report, previous, points)
        for tool in TOOLS:
            physical = [row for row in evidence["rows"] if row["tool"] == tool]
            original = [row for row in record["scores"]["groups"] if (row["tool"], row["wording"]) == (tool, question)]
            assert len(physical) == 2 and len(original) == 1 and physical[0]["support"] == physical[1]["support"]
            weights = physical[0]["support"]
            assert sum(weights) == 40
            excess, oracle, restore = {}, {}, {}
            for arm in ARMS:
                risks, floors, repairs = [], [], []
                for index, (a, b) in enumerate(CONTEXTS):
                    outcomes = []
                    for row in physical:
                        p = [row[state]["forecast"][index] for state in STATES]
                        logits = [held[arm][a][b, probability] for probability in p]
                        clean, _, repaired = [interpolate(fits[arm][a, b], raw) for raw in logits]
                        risks.append(weights[index] / 80 * 2 * (p[0] - clean)**2)
                        repairs.append(abs(clean - repaired))
                        outcomes.append((logits[0], p[0]))
                    raw, target = zip(*outcomes, strict=True)
                    floors.append(weights[index] / 40 * monotone_floor(raw, target))
                excess[arm], oracle[arm], restore[arm] = fsum(risks), fsum(floors), max(repairs)
                assert excess[arm] + 1e-12 >= oracle[arm]
            gain = min(excess[arm] for arm in TEXT) - excess["addressed"]
            changes = {arm: original[0]["excessBrier"][arm] - excess[arm] for arm in ARMS}
            keep = excess["addressed"] <= 0.02 and gain >= -0.002 and restore["addressed"] <= 1e-6
            rows.append({"originalRun": record["run"], "tool": tool, "wording": question, "excessBrier": excess,
                         "improvementVsOriginal": changes, "oracleMonotoneFloor": oracle,
                         "advantageVsBestText": gain, "restoreError": restore, "keep": keep})
    return rows


def main():
    started = monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    evidence = observe()
    source = {run: (RESULTS / f"rtm-autoresearch-{run}.json").read_bytes() for run in ("157", "160", "161")}
    records = {run: json.loads(payload) for run, payload in source.items()}
    assert all(records[run]["run"] == run and records[run]["scores"]["keep"] for run in source)
    assert all(records[run]["evidenceDigest"] == evidence["evidenceDigest"]
               and records[run]["physicalCalls"] == evidence["calls"]
               and records[run]["calibrationArtifactDigest"] == sha256(source["157"]).hexdigest()
               for run in ("160", "161"))
    curve = monotone_curve([0, 0, 2, 3], [0.25, 0.75, 0.25, 1])
    assert curve == ([0, 2, 3], [5 / 12, 5 / 12, 1])
    assert abs(interpolate(curve, 2.5) - (1 + 5 / 12) / 2) <= 1e-12
    rows = [row for run in ("160", "161") for row in evaluate(records[run], records["157"], evidence)]
    assert len(rows) == 8 and monotonic() - started <= 30
    verify_or_print({"run": "162", "sourceArtifacts": {run: sha256(payload).hexdigest() for run, payload in source.items()},
                     "evidenceDigest": evidence["evidenceDigest"], "physicalCalls": evidence["calls"],
                     "rows": rows, "keep": all(row["keep"] for row in rows)}, args.verify)


if __name__ == "__main__":
    main()
