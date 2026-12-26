"""Post-seal decomposition of paired responses to opposite layer-42 writes."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_parity_check import counts
from rtm_repair_memodaydory_parity_gap import possible

REG = "ab71c8b8f81b95de644c506512fd26cc5f8addfa"
PARTS = ("odd_mean", "odd_contrast", "even_mean", "even_contrast")


def summarize(scores, yes, layout, gate):
    """Summarize score changes by evidence use, scenario and component."""
    if (
        not isinstance(scores, np.ndarray)
        or scores.shape != (10, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or not isinstance(yes, np.ndarray)
        or yes.dtype != np.bool_
        or yes.shape != (8, 4, 2)
        or not isinstance(layout, np.ndarray)
        or layout.shape != (8, 4)
        or not np.issubdtype(layout.dtype, np.integer)
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
        or not isinstance(gate, np.ndarray)
        or gate.shape != (8, 4)
        or gate.dtype != np.float32
        or not np.isfinite(gate).all()
        or (np.abs(gate) > 1).any()
    ):
        raise ValueError("Unexpected trial layout")
    s = scores.reshape(10, 32, 2)
    target = yes.reshape(32, 2)
    g = gate.ravel()
    off = g == 0
    if not all(np.array_equal(s[k, off], s[0, off]) for k in (2, 5)):
        raise ValueError("Observed a response on a bypassed pair")
    votes, fixed, lost = counts(s[0], s[2], s[5], target)
    credits = fixed - lost
    legal = possible(s[0])
    if legal.shape != (32, 4) or legal.dtype != np.bool_:
        raise ArithmeticError("Incorrect contrast envelope")
    truth = (s > 0) == target
    good = votes == target
    safe = (np.abs(s[[0, 2, 5]].astype(np.float64)) > 1e-5).all(0)

    def count(mask):
        hits = truth[:, mask].sum((1, 2))
        numer = credits[:, mask].sum((1, 2))
        changes = good[:, mask]
        return {
            "pairs": int(mask.sum()),
            "hits": hits.tolist(),
            "subset_hits": changes.sum((1, 2)).tolist(),
            "subset_both": changes.all(2).sum(1).tolist(),
            "subset_fixed": (changes & ~changes[0]).sum((1, 2)).tolist(),
            "subset_lost": (~changes & changes[0]).sum((1, 2)).tolist(),
            "credit_numerators": numer.tolist(),
            "fixed_numerators": fixed[:, mask].sum((1, 2)).tolist(),
            "lost_numerators": lost[:, mask].sum((1, 2)).tolist(),
            "odd_numerator": int(numer[:2].sum()),
            "even_numerator": int(numer[2:].sum()),
            "vs_reverse": int(hits[2] - hits[5]),
            "direction": bool(hits[2] > hits[5] and numer[:2].sum() > 0),
            "outside_near_zero_rows": int(safe[mask].sum()),
            "outside_near_zero_numerators": (credits[:, mask] * safe[mask])
            .sum((1, 2))
            .tolist(),
        }

    active = g != 0
    correct = (g > 0) == (target[:, 0] != target[:, 1])
    scenarios = layout.ravel() // 4
    blocked = {}
    excluded = {}
    for k in (0, 2, 3, 4, 5):
        index = (s[k] > 0).astype(np.int64) @ np.array([2, 1])
        mask = ~legal[np.arange(32), index]
        blocked[k] = mask
        excluded[str(k)] = {
            "pairs": int(mask.sum()),
            "fixed": int((truth[k, mask] & ~truth[0, mask]).sum()),
            "lost": int((~truth[k, mask] & truth[0, mask]).sum()),
            "both": int(truth[k, mask].all(1).sum()),
        }
    if blocked[0].any():
        raise ArithmeticError("Baseline score signs must be reachable at scale one")
    overall = count(np.ones(32, dtype=bool))
    left = [count(scenarios != u) for u in range(8)]
    traces = []
    for j in range(32):
        traces.append(
            {
                "batch": j // 4,
                "pair": j % 4,
                "source": int(layout.flat[j]),
                "scenario": int(scenarios[j]),
                "gate": float(g[j]),
                "base_plus_minus": s[[0, 2, 5], j].tolist(),
                "yes": target[j].tolist(),
                "legal": legal[j].tolist(),
                "unreachable": [k for k in blocked if blocked[k][j]],
                "near_zero": (~safe[j]).tolist(),
                "votes": votes[:, j].tolist(),
                "credit_numerators": credits[:, j].tolist(),
            }
        )
    return {
        "registration": REG,
        "parts": list(PARTS),
        "denominator": 24,
        "overall": overall,
        "near_zero_rows": int((~safe).sum()),
        "leave_out": left,
        "by_scenario": [count(scenarios == u) for u in range(8)],
        "consistent_direction": overall["direction"]
        and all(x["direction"] for x in left),
        "active_right": count(active & correct),
        "active_wrong": count(active & ~correct),
        "abstain": count(off),
        "outside_contrast": excluded,
        "traces": traces,
    }


def report(folder, seal):
    # Reconstruct all three reports and compare with saved files. The caller
    # separately verifies the publication commit before invoking this script.
    from rtm_repair_memodaydory_recall_score import report as verified

    for stage, filename in (
        ("score", "scores"),
        ("verify", "check"),
        ("detail", "detail"),
    ):
        saved = json.loads((folder / f"{filename}.json").read_text())
        if (
            json.loads(json.dumps(verified(stage, folder, seal), allow_nan=False))
            != saved
        ):
            raise ValueError(f"Invalid upstream stage {stage}")
    from rtm_repair_memodaydory_recall_prepare import TEST, design, targets

    data = io.load(folder / "recall.json", seal)
    result = summarize(
        data["scores"], targets(TEST)[0], design(TEST)[1], data["gate"][2]
    )
    if (
        result["overall"]["hits"]
        != json.loads((folder / "scores.json").read_text())["hits"]
    ):
        raise ArithmeticError("Mismatched score totals")
    return {"seal": seal, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("seal")
    args = parser.parse_args()
    print(json.dumps(report(args.folder, args.seal), sort_keys=True, allow_nan=False))
