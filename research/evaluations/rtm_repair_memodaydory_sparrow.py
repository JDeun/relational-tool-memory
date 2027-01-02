"""SPARROW. Calibrate a latent three-way dependence from independent tools."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb, prod

# Insertion order supplies the specified MAP tie break.
RHO = {"positive": Q(2, 3), "zero": Q(0), "negative": Q(-2, 3)}
PRIOR = {"positive": Q(1, 2), "zero": Q(1, 4), "negative": Q(1, 4)}
REPORTS = ((3, 4, 5), (3, 4, 5), (1, 3, 5))
TRUTHS = tuple(product((1, -1), repeat=3))
METHODS = ("mixture", "map", "history", "ignore", "oracle")
FEES = (Q(1, 256), Q(1, 64))
USES = (1, 8, 64)


def trials(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def posterior(n, k):
    # One sign product, not three independently counted channel labels.
    likelihood = {e: trials(n, k, (1 + rho) / 2) for e, rho in RHO.items()}
    evidence = sum(PRIOR[e] * v for e, v in likelihood.items())
    post = {e: PRIOR[e] * x / evidence for e, x in likelihood.items()}
    mean = sum(post[e] * rho for e, rho in RHO.items())
    return likelihood, evidence, post, mean, max(post, key=post.get)


def stance(mean):
    return "trust" if mean > 0 else "reverse" if mean < 0 else "ignore"


def tables(reports):
    # Per world, sum over counts and truths is exactly the same integer unit.
    unit = 24 * prod(d**n for n, _, d in reports)
    data = {e: [] for e in RHO}
    for counts in product(*(range(n + 1) for n, _, _ in reports)):
        row = {e: [] for e in RHO}
        for truth in TRUTHS:
            mass = 1
            for k, s, (n, p, d) in zip(counts, truth, reports, strict=True):
                positive = p if s == 1 else d - p
                mass *= comb(n, k) * positive**k * (d - positive) ** (n - k)
            for e, rho in RHO.items():
                row[e].append(mass * (3 + int(3 * rho) * prod(truth)))
        for e in RHO:
            data[e].append(tuple(row[e]))
    if any(sum(map(sum, rows)) != unit for rows in data.values()):
        raise ArithmeticError("truth and report mass must sum to one")
    return unit, data


def pick(row):
    return tuple(
        1 if sum(m * t[i] for m, t in zip(row, TRUTHS, strict=True)) >= 0 else -1
        for i in range(3)
    )


def predict(data, post):
    # Integrate world and observed-report likelihood together. Averaging
    # normalized per-world answer probabilities here would miss this update.
    return tuple(
        pick([sum(post[e] * data[e][j][i] for e in RHO) for i in range(8)])
        for j in range(len(data["zero"]))
    )


def metrics(rows, unit, policy, ignore):
    hits = [0, 0, 0]
    joint = match = match_bits = match_c = fix = loss = 0
    for row, pred, baseline in zip(rows, policy, ignore, strict=True):
        mass = sum(row)
        match += mass * (pred == baseline)
        match_bits += mass * sum(a == b for a, b in zip(pred, baseline, strict=True))
        match_c += mass * (pred[2] == baseline[2])
        for weight, truth in zip(row, TRUTHS, strict=True):
            for i in range(3):
                hits[i] += weight * (pred[i] == truth[i])
            joint += weight * (pred == truth)
            if pred[2] != baseline[2]:
                fix += weight * (pred[2] == truth[2])
                loss += weight * (baseline[2] == truth[2])
    return {
        "mean": Q(sum(hits), 3 * unit),
        "joint": Q(joint, unit),
        **{name: Q(h, unit) for name, h in zip("ABC", hits, strict=True)},
        "match_ignore": Q(match, unit),
        "match_bits": Q(match_bits, 3 * unit),
        "match_C": Q(match_c, unit),
        "C_fixes": Q(fix, unit),
        "C_losses": Q(loss, unit),
    }


def weighted(rows):
    if sum(w for w, _ in rows) != 1:
        raise ArithmeticError("invalid weights")
    return {k: sum(w * row[k] for w, row in rows) for k in rows[0][1]}


def probe(n, k, unit, data, known):
    like, evidence, post, mean, mode = posterior(n, k)
    mixture = predict(data, post)
    results = {}
    for e in RHO:
        policies = {
            "mixture": mixture,
            "map": known[mode],
            "history": known["positive"],
            "ignore": known["zero"],
            "oracle": known[e],
        }
        results[e] = {
            m: metrics(data[e], unit, rule, known["zero"])
            for m, rule in policies.items()
        }
    avg = {m: weighted([(post[e], results[e][m]) for e in RHO]) for m in METHODS}
    if not (
        avg["oracle"]["mean"]
        >= avg["mixture"]["mean"]
        >= max(avg[m]["mean"] for m in ("ignore", "map", "history"))
    ):
        raise ArithmeticError("posterior decision not optimal")
    return (
        like,
        results,
        {
            "positive": k,
            "prob": evidence,
            "posterior": post,
            "rho_mean": mean,
            "stance": stance(mean),
            "map_world": mode,
            "avg": avg,
        },
    )


def summarize(n, unit, data, known):
    rows = [probe(n, k, unit, data, known) for k in range(n + 1)]

    def by_stance(weights):
        return {
            s: sum(
                (
                    w
                    for w, (_, _, r) in zip(weights, rows, strict=True)
                    if r["stance"] == s
                ),
                Q(0),
            )
            for s in ("trust", "ignore", "reverse")
        }

    worlds = {}
    for e in RHO:
        scores = {
            m: weighted([(like[e], raw[e][m]) for like, raw, _ in rows])
            for m in METHODS
        }
        for m in METHODS:
            avg = scores[m]
            avg["minus_history"] = avg["mean"] - scores["history"]["mean"]
            avg["minus_ignore"] = avg["mean"] - scores["ignore"]["mean"]
            avg["oracle_loss"] = scores["oracle"]["mean"] - avg["mean"]
        worlds[e] = {
            "stance": by_stance([like[e] for like, _, _ in rows]),
            "methods": scores,
        }
    summary = {
        m: weighted([(PRIOR[e], worlds[e]["methods"][m]) for e in RHO]) for m in METHODS
    }
    for m in METHODS:
        check = weighted([(r["prob"], r["avg"][m]) for _, _, r in rows])
        if any(summary[m][key] != value for key, value in check.items()):
            raise ArithmeticError("conditional and marginal scoring disagree")
    return {
        "n": n,
        "by_positive": [r for _, _, r in rows],
        "by_world": worlds,
        "methods": summary,
        "stance": by_stance([r["prob"] for _, _, r in rows]),
    }


def best(rows, m, fee, uses):
    def value(row):
        return row["methods"][m]["mean"] - fee * row["n"] / uses

    row = max(rows, key=lambda r: (value(r), -r["n"]))
    cost = fee * row["n"] / uses
    return {
        "n": row["n"],
        "cost": cost,
        "net": value(row),
        "mean": row["methods"][m]["mean"],
        "joint": row["methods"][m]["joint"],
        "over_zero": value(row) - value(rows[0]),
        "world_net": {
            e: world["methods"][m]["mean"] - cost
            for e, world in row["by_world"].items()
        },
    }


def main():
    unit, data = tables(REPORTS)
    known = {e: tuple(map(pick, rows)) for e, rows in data.items()}
    rows = [summarize(n, unit, data, known) for n in range(13)]
    return {
        "rho": RHO,
        "prior": PRIOR,
        "reports": REPORTS,
        "rows": rows,
        "best": {
            str(f): {str(u): {m: best(rows, m, f, u) for m in METHODS} for u in USES}
            for f in FEES
        },
        "scope": "Stance and MAP environment use only calibration products. Mixture updates the joint model on current report counts. Joint is all three correct under mean-accuracy decisions. match_ignore compares all three choices. match_bits averages bit agreement. C fixes and losses are relative to ignoring. The cost per observed independent tool includes all three interventions, charged once across uses.",
    }


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, default=str))
