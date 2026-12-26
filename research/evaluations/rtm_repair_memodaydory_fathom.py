"""FATHOM. Compare two kinds of historical evidence with one new-tool probe."""

import json
from fractions import Fraction

import rtm_repair_memodaydory_sundial as s


def split_masses():
    """First F and second Z from different events of the same historical tool."""
    return [
        tuple(
            sum(
                w * 8 * (p if f else 8 - p) * s.probe(p, e, "Z", z)
                for w, p, e in s.tools(sigma)
            )
            for sigma in s.SIGMAS
        )
        for f, z in s.ANSWERS
    ]


def one_probe(kind):
    """Keep the root and the four depth-one stop lists of the frozen planner."""
    stops, branches = s.tree(kind)
    return stops, [((left[0], []), (right[0], [])) for left, right in branches]


def mean_policy(node, weights):
    """Represent the mean alone by a mixture of zero and its signed endpoint."""
    diff = weights[2] - weights[0]
    return s.plan(node, (max(-diff, 0), sum(weights) - abs(diff), max(diff, 0)))


def check_f(weights, scores):
    """Verify the exact decision and gain, including the zero-mean case."""
    signed = abs(weights[2] - weights[0])
    total = sum(weights)
    probe = 9 * signed > total
    if any(row[2] != s.FUTURE_DEN * probe for row in scores):
        raise ArithmeticError("F probe disagrees with strict 1/9 threshold")
    hits = sum(w * row[1] for w, row in zip(weights, scores, strict=True))
    if 128 * hits != s.FUTURE_DEN * (64 * total + 9 * signed * probe):
        raise ArithmeticError("F hit gain mismatch")


def summarize(totals, denominator):
    metrics = s.summarize(totals, denominator)
    metrics["reward"] = str((Fraction(metrics["H"]) + Fraction(metrics["J"])) / 2)
    return metrics


def evaluate(design, n, kind, histories):
    node = one_probe(kind)
    fixed = [s.plan(node, w) for w in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    oracle = tuple(fixed[i][i] for i in range(3))
    totals = {k: [0] * 4 for k in ("mean", "zero", "oracle")}
    for weights in histories:
        scores = mean_policy(node, weights)
        if kind == "F":
            check_f(weights, scores)
        for name, policy in (("mean", scores), ("zero", fixed[1]), ("oracle", oracle)):
            # Score on the true posterior, even for policies ignoring it.
            for w, row in zip(weights, policy, strict=True):
                for i, value in enumerate(row):
                    totals[name][i] += w * value
    denominator = 3 * s.PAST_DEN**n * s.FUTURE_DEN
    return {
        "design": design,
        "n": n,
        "kind": kind,
        "histograms": len(histories),
        **{k: summarize(v, denominator) for k, v in totals.items()},
    }


def study():
    split = split_masses()
    rows = []
    for design, masses in (
        ("verified", s.merge_mixed(s.past_bins())),
        ("split", split),
    ):
        for n in (0, 1, 2, 4, 8, 16):
            histories = list(s.posteriors(n, masses))
            if any(sum(col) != s.PAST_DEN**n for col in zip(*histories, strict=True)):
                raise ArithmeticError("history mass mismatch")
            rows.extend(evaluate(design, n, kind, histories) for kind in s.KINDS)
    return {
        "study": "FATHOM",
        "sigma_order": s.SIGMAS,
        "split_order": s.ANSWERS,
        "split_masses": split,
        "split_denominator": s.PAST_DEN,
        "F_gain_per_abs_mean_if_probed": "9/128",
        "F_probe_iff_abs_mean_above": "1/9",
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, indent=2))
