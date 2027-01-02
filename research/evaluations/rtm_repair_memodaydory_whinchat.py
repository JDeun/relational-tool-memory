"""WHINCHAT. Calibrate each frozen Dory read with one neutral reference."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_nightjar as n
import torch

k, u = n.k, n.u
SEEDS = tuple(range(1846101, 1846113))
METHODS = ("raw", "neutral", "swapped")
TOL = 1e-10


def grid():
    main = tuple(Q(i, 128) for i in range(1, 128) if i != 64)
    near = tuple(Q(1, 2) + Q(s, 2**b) for b in (12, 20) for s in (-1, 1))
    return main + near


def weights(p):
    return torch.tensor([(float(a), float(1 - a)) for a in p], dtype=k.DT)


def corrections(base, raw, neutral, swapped):
    """Edit only conflict logits. Identical signals always use the clean head."""
    if raw.shape != swapped.shape or neutral.shape != (2, 1, 2) or raw.shape[-1] != 2:
        raise ValueError("expected both horizons, two conflict inputs per weight")
    result = {}
    for key, score in zip(METHODS, (raw, raw - neutral, raw - swapped), strict=True):
        full = base.expand(-1, raw.shape[1], -1).clone()
        full[:, :, k.CONFLICT] = score
        result[key] = full
    return result


def measure(stack, model, p, direct):
    """Cache neutral scores separately. Reversed weights incur another read."""
    base = u.apply(model.heads["base"], model.clean)
    w = weights(p)
    half = weights((Q(1, 2),))
    paths = {}
    for h in k.SITES:

        def score(i, rows, h=h):
            frame = k.drive(stack, i, h, model.keys[i, h], rows, direct)
            return u.scores(model.heads[h][i], frame.hidden[i])

        neutral = torch.stack([score(i, half) for i in (0, 1)])
        raw = torch.stack([score(i, w) for i in (0, 1)])
        reverse = torch.stack([score(i, w.flip(-1)) for i in (0, 1)])
        paths[str(h)] = corrections(base, raw, neutral, reverse)
    paths["selected"] = {
        key: torch.stack([paths[str(h)][key][i] for i, h in enumerate(model.route)])
        for key in METHODS
    }
    return paths


def statistics(score, reference):
    margin = score * reference
    different = u.labels(score) != reference
    return {
        "mismatch": int(different.sum()),
        "ties": int((score == 0).sum()),
        "min_signed": float(margin.min()),
        "min_abs": float(score.abs().min()),
    }


def assess(raw, direct, target, base):
    """Compare to posterior decisions only, without drawing a target channel."""
    for s in (raw, direct):
        if not torch.equal(
            s[:, :, [0, 3]], base.expand(-1, s.size(1), -1)[:, :, [0, 3]]
        ):
            raise ArithmeticError("changed agreeing signals")
    a, b, y = (s[:, :, k.CONFLICT] for s in (raw, direct, target))
    peak = k.errors([a], [b])
    if peak > TOL:
        raise ArithmeticError("expanded read diverged")
    cells = []
    for i in range(2):
        for j in range(2):
            cells.append(statistics(a[i, :, j], y[i, :, j]))
    return {
        **statistics(a, y),
        "by_signal": cells,
        "main_mismatch": int((u.labels(a[:, :-4]) != y[:, :-4]).sum()),
        "near_mismatch": int((u.labels(a[:, -4:]) != y[:, -4:]).sum()),
        "mismatch_by_probability": (u.labels(a) != y).sum((0, 2)).tolist(),
        "direct_mismatch": int((u.labels(b) != y).sum()),
        "vs_direct": int((u.labels(a) != u.labels(b)).sum()),
        "max_abs_vs_direct": peak,
    }


def workload(rows):
    # One position per horizon, two conflicting signals and two horizons.
    # The neutral calibration pays for each of the four stored scores once.
    # The direct expansion is audited separately on exactly the same rows.
    return {
        "raw": {"prepare": 0, "online": 4 * rows, "total": 4 * rows, "stored": 0},
        "neutral": {
            "prepare": 4,
            "online": 4 * rows,
            "total": 4 * (rows + 1),
            "stored": 4,
        },
        "swapped": {"prepare": 0, "online": 8 * rows, "total": 8 * rows, "stored": 0},
        "audit_each_path": {
            "positions": 3,
            "neutral_reads": 3 * 4,
            "original_reads": 3 * 4 * rows,
            "reversed_reads": 3 * 4 * rows,
            "all_reads": 3 * 4 * (2 * rows + 1),
            "token_steps_including_both_ticks": 2 * 3 * 4 * (2 * rows + 1),
        },
    }


@torch.no_grad()
def audit(seed, p):
    stack = k.t.make(seed)
    model = n.fit(stack, seed)
    actual = measure(stack, model, p, False)
    expanded = measure(stack, model, p, True)
    base = u.apply(model.heads["base"], model.clean)
    target = n.channel_rule(p)
    summary = {}
    for site, row in actual.items():
        summary[site] = {
            key: assess(score, expanded[site][key], target, base)
            for key, score in row.items()
        }
    return {
        "seed": seed,
        "route": model.route,
        "validation": model.counts.tolist(),
        "paths": summary,
    }


def summarize(cases):
    result = {}
    for site in cases[0]["paths"]:
        result[site] = {}
        for method in METHODS:
            rows = [case["paths"][site][method] for case in cases]
            sums = {
                key: sum(row[key] for row in rows)
                for key in (
                    "mismatch",
                    "ties",
                    "main_mismatch",
                    "near_mismatch",
                    "direct_mismatch",
                    "vs_direct",
                )
            }
            result[site][method] = {
                **sums,
                "networks_affected": sum(r["mismatch"] > 0 for r in rows),
                "min_signed": min(r["min_signed"] for r in rows),
                "min_abs": min(r["min_abs"] for r in rows),
                "max_abs_vs_direct": max(r["max_abs_vs_direct"] for r in rows),
                "all_match": not sums["mismatch"] and not sums["vs_direct"],
            }
    return result


def evaluate():
    p = grid()
    cases = [audit(seed, p) for seed in SEEDS]
    return {
        "p": [str(value) for value in p],
        "by_signal_order": [[time, token] for time in u.QUERIES for token in (13, 14)],
        "conflict_decisions_per_path": 4 * len(p) * len(cases),
        "reads_per_network": workload(len(p)),
        "summary": summarize(cases),
        "cases": cases,
    }


if __name__ == "__main__":
    k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
