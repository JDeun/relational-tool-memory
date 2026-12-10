import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import comb, fsum, isclose
from pathlib import Path
import signal
import sys

import torch

from qwen_joint_pair_sparse import ARMS, QUESTIONS, addressed_row, physical_fixture, score
from qwen_joint_pair_unequal import addressed_input_registry
from two_mode_factorized import verify_or_print


def forecasts(cases, report):
    _, register = addressed_input_registry()
    grouped = defaultdict(dict)
    seen = {}
    anchors = report["anchor"]
    slopes = report["coefficients"]
    for case, prediction in zip(cases, report["predictions"], strict=True):
        tool, n, cue, count = (case[key] for key in ("tool", "n", "rare", "count"))
        key = (tool, n, cue, count)
        inputs = register([addressed_row(case, "clean", arm) for arm in ARMS])
        logits = [prediction[arm][0] for arm in ARMS]
        if key in seen:
            assert seen[key] == (inputs, logits)
            continue
        seen[key] = inputs, logits
        nearest = (torch.tensor(logits, dtype=torch.float64) - anchors[cue]) * slopes[cue]
        grouped[tool, n][cue, count] = nearest.sigmoid().tolist()
    assert len(grouped) == 4
    for (_, n), estimates in grouped.items():
        assert set(estimates) == {(cue, count) for cue in (0, 1) for count in range(n + 1)}
    return grouped


def risks(n, estimates, point):
    p = point / 100
    weights = [comb(n, count) * point**count * (100 - point)**(n - count) / 100**n
               for count in range(n + 1)]
    internal = {
        arm: fsum(weights[count] * (values[index] - p)**2
                  for (_, count), values in estimates.items())
        for index, arm in enumerate(ARMS)
    }
    variance = p * (1 - p)
    direct_raw = 2 * variance / n
    direct_shrink = 2 * (n * variance + (1 - 2 * p)**2) / (n + 2)**2
    return {**internal, "directRaw": direct_raw, "directShrink": direct_shrink}


def summarize(n, estimates, previous):
    grid = [risks(n, estimates, point) for point in range(101)]
    for arm, values in previous["excessBrier"].items():
        assert isclose((grid[25][arm] + grid[75][arm]) / 2, values, rel_tol=1e-12, abs_tol=1e-14)
    gain = [row["normalized"] - row["shrink"] for row in grid]
    direct_gap = [row["shrink"] - min(row["directRaw"], row["directShrink"]) for row in grid]
    sign_changes = [[point - 1, point] for point, delta in enumerate(gain[1:], 1)
                    if (delta > 0) != (gain[point - 1] > 0)]

    def limits(start, end):
        worst_gain = min(range(start, end + 1), key=gain.__getitem__)
        worst_direct = max(range(start, end + 1), key=direct_gap.__getitem__)
        return {"minGain": gain[worst_gain], "minGainAtPercent": worst_gain,
                "maxDirectGap": direct_gap[worst_direct], "maxDirectGapAtPercent": worst_direct,
                "keep": gain[worst_gain] >= -0.002 and direct_gap[worst_direct] <= 0.02}

    return {"signChangesPercent": sign_changes, "all": limits(0, 100), "interior": limits(20, 80)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    signal.alarm(30)
    raw_fixture = sys.stdin.buffer.read()
    raw_parent = args.parent.read_bytes()
    fixture = json.loads(raw_fixture)
    parent = json.loads(raw_parent)
    assert fixture["schema"] == "rtm/m4-pair-lm-fixture/1" and parent["run"] == "151"
    assert parent["device"] == "cuda" and sha256(raw_fixture).hexdigest() == parent["calibrationFixtureDigest"]
    cases, evidence = physical_fixture()
    assert all(parent[key] == value for key, value in evidence.items())
    scored = score(parent, fixture, cases)
    assert scored["keep"]
    verify_or_print({**parent, "scores": scored}, args.parent)
    previous = {(row["tool"], row["wording"], row["rareSupport"]): row for row in scored["rows"]}
    rows = []
    for question, report in zip(QUESTIONS, parent["reports"], strict=True):
        for (tool, n), estimates in forecasts(cases, report).items():
            limits = summarize(n, estimates, previous[tool, question, n])
            rows.append({"tool": tool, "wording": question, "rareSupport": n, **limits})
    assert len(rows) == 8
    result = {"run": "152", "parentDigest": sha256(raw_parent).hexdigest(), **evidence, "rows": rows,
              "defaultKeep": all(row["all"]["keep"] for row in rows),
              "interiorKeep": all(row["interior"]["keep"] for row in rows)}
    verify_or_print(result, args.verify)


if __name__ == "__main__":
    main()
