"""R5605. Exact old-rule validity when a verification source can change type."""

import hashlib
import json
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path

REG = "82ca5df499d2859538685d22451661c621cf4347"
DEST = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "rtm-autoresearch-5605-confirmation-reliability-reference.json"
)
SIZES = (0, 1, 2, 4, 8, 16)
LAWS = {"stable": F(0), "switch": F(1, 4)}
HALF, FIRST, UNKNOWN = F(1, 2), F(4, 5), F(7, 10)
SOURCE = {"random": HALF, "reliable": F(9, 10)}
OBS = tuple(product(range(2), repeat=3))


def probability(match, accuracy):
    return accuracy if match else 1 - accuracy


def posterior(e, r, q, accuracy):
    """Marginalize H before conditioning on R,Q. E and C are independent fair bits."""
    a = probability(e == r, FIRST)
    b = probability(e == q, accuracy)
    return a * b / (a * b + (1 - a) * (1 - b))


def flips(accuracy):
    # Check strict reversal in both directions. An exact tie retains R.
    down = posterior(0, 0, 1, accuracy) < HALF
    up = posterior(0, 1, 0, accuracy) > HALF
    assert down == up == (accuracy > FIRST)
    return down


def atoms(n, k, switch):
    """Joint probabilities of K,E,R,Q and the hidden old/current types and label."""
    groups = {obs: [] for obs in OBS}
    for old, now in product(SOURCE, repeat=2):
        p = SOURCE[old]
        history = comb(n, k) * p**k * (1 - p) ** (n - k)
        # 1/8 for (H_old, E, C). The type transition happens only on this check.
        prior = history * probability(now != old, switch) / 8
        if not prior:
            continue
        for e, c, r, q in product(range(2), repeat=4):
            joint = (
                prior * probability(r == c, FIRST) * probability(q == c, SOURCE[now])
            )
            groups[e, r, q].append((old, now, int(c == e), joint))
    return groups


def assumptions(n, k, switch):
    # Count likelihood ratio. The binomial coefficient cancels between types.
    odds = F(9, 5) ** k * F(1, 5) ** (n - k)
    old = odds / (1 + odds)
    now = (1 - switch) * old + switch * (1 - old)
    return (
        old,
        now,
        {
            "first": HALF,
            "unknown": UNKNOWN,
            "empirical": F(k, n) if n else UNKNOWN,
            "ignoreSwitch": HALF + F(2, 5) * old,
            "bayes": HALF + F(2, 5) * now,
        },
    )


def count(n, k, switch):
    groups = atoms(n, k, switch)
    pooled = [atom for group in groups.values() for atom in group]
    mass = sum(w for _, _, _, w in pooled)
    old, now, accuracy = assumptions(n, k, switch)
    assert old == sum(w for h, _, _, w in pooled if h == "reliable") / mass
    assert now == sum(w for _, h, _, w in pooled if h == "reliable") / mass
    keys = (*accuracy, "known")
    losses = {h: dict.fromkeys(keys, F(0)) for h in SOURCE}
    rows = []
    errors = []
    for (e, r, q), group in groups.items():
        labels = [sum(w for _, _, y, w in group if y == i) for i in (0, 1)]
        joint = sum(labels)
        target = labels[1] / joint
        prediction = {m: posterior(e, r, q, a) for m, a in accuracy.items()}
        errors.append(abs(target - prediction["bayes"]))
        known = {}
        for h, source_accuracy in SOURCE.items():
            subset = [(y, w) for _, t, y, w in group if t == h]
            known[h] = sum(y * w for y, w in subset) / sum(w for _, w in subset)
            errors.append(abs(known[h] - posterior(e, r, q, source_accuracy)))
            for method, p in dict(prediction, known=known[h]).items():
                losses[h][method] += sum(w * (y - p) ** 2 for y, w in subset)
        rows.append(
            {
                "e": e,
                "r": r,
                "q": q,
                "mass": joint,
                "conditionalMass": joint / mass,
                "labelMass": labels,
                "target": target,
                "prediction": prediction,
                "known": known,
            }
        )
    # Prior to Q the first-stage probability must also agree with enumeration.
    for e, r in product(range(2), repeat=2):
        pair = [row for row in rows if row["e"] == e and row["r"] == r]
        estimate = sum(a["labelMass"][1] for a in pair) / sum(a["mass"] for a in pair)
        errors.append(abs(estimate - probability(e == r, FIRST)))
    risks = {m: sum(losses[h][m] for h in SOURCE) / mass for m in keys}
    by_type = {}
    for h in SOURCE:
        joint = sum(w for _, t, _, w in pooled if t == h)
        by_type[h] = {"mass": joint, "risk": {m: losses[h][m] / joint for m in keys}}
    assert max(errors) == 0
    assert risks["known"] <= risks["bayes"] <= min(risks[m] for m in accuracy)
    assert risks["bayes"] == sum(
        row["conditionalMass"] * row["target"] * (1 - row["target"]) for row in rows
    )
    return {
        "k": k,
        "mass": mass,
        "pOldReliable": old,
        "pCurrentReliable": now,
        "accuracy": accuracy,
        "risk": risks,
        "byCurrent": by_type,
        "maxError": max(errors),
        "rows": rows,
    }


def experiment(n, switch):
    counts = [count(n, k, switch) for k in range(n + 1)]
    assert sum(a["mass"] for a in counts) == 1
    risk = {m: sum(a["mass"] * a["risk"][m] for a in counts) for m in counts[0]["risk"]}
    minimum = {
        m: next((a["k"] for a in counts if flips(a["accuracy"][m])), None)
        for m in counts[0]["accuracy"]
    }
    minimum["known"] = {h: 0 if flips(p) else None for h, p in SOURCE.items()}
    lucky = counts[-1]["byCurrent"]["random"]
    if n:
        assert lucky["risk"]["empirical"] == HALF > lucky["risk"]["first"]
    return {
        "counts": counts,
        "risk": risk,
        "minFlip": minimum,
        "maxError": max(a["maxError"] for a in counts),
        "randomAllSuccess": {
            "jointMass": lucky["mass"],
            "probabilityGivenRandom": 2 * lucky["mass"],
            "empiricalExcessOverFirst": lucky["risk"]["empirical"]
            - lucky["risk"]["first"],
        },
    }


def numeric(record, nested=()):
    """Provide floats for scoring alongside exact rational audit values."""

    def convert(x, cast):
        if isinstance(x, F):
            return cast(x)
        if isinstance(x, dict):
            return {k: convert(v, cast) for k, v in x.items()}
        if isinstance(x, list):
            return [convert(v, cast) for v in x]
        return x

    main = {k: v for k, v in record.items() if k not in nested}
    out = convert(main, float)
    out["exact"] = convert(main, str)
    if nested:
        key, *rest = nested
        out[key] = [numeric(v, rest) for v in record[key]]
    return out


def report():
    doc = {
        "run": 5605,
        "registration": REG,
        "law": {
            "first": str(FIRST),
            "source": {h: str(a) for h, a in SOURCE.items()},
            "switch": {name: str(s) for name, s in LAWS.items()},
            "emptyEmpirical": str(UNKNOWN),
            "prior": "Independent fair E, C and old type. K counts past matches. Only the current type can switch.",
        },
        "axes": {
            "rows": "Lexicographic E,R,Q. mass is joint with K, conditionalMass is given K.",
            "labelMass": "Joint K,E,R,Q,Y for Y=0,1 in order. Y=1 iff E=C.",
            "target": "P(Y=1 | K,E,R,Q), evaluation only.",
            "accuracy": "Assumed Q accuracy before seeing Q. first ignores Q, empirical uses K/n without clipping.",
            "known": "Oracle conditioned on the actual current type. Risk integrates its type-specific predictions.",
            "minFlip": "Smallest K that strictly reverses R on R!=Q. Ties retain R. Null means never.",
            "randomAllSuccess": "Current source random and K=n. At n=0 all-success is vacuous.",
        },
    }
    for name, switch in LAWS.items():
        doc[name] = {}
        previous = F(1)
        for n in SIZES:
            result = experiment(n, switch)
            risk = result["risk"]
            assert risk["known"] <= risk["bayes"] <= previous
            assert risk["first"] == F(4, 25)
            assert risk["unknown"] == F(84, 589)
            assert risk["known"] == (F(4, 25) + F(36, 481)) / 2
            previous = risk["bayes"]
            doc[name][str(n)] = numeric(result, ("counts", "rows"))
    doc["maxError"] = max(d["maxError"] for name in LAWS for d in doc[name].values())
    doc["pass"] = doc["maxError"] < 1e-12
    return doc


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    result = report()
    payload = (
        json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(payload)
    assert DEST.read_bytes() == payload.encode()
    print(hashlib.sha256(DEST.read_bytes()).hexdigest(), "maxError", result["maxError"])
    for name in LAWS:
        for n, data in result[name].items():
            print(name, n, data["risk"], data["minFlip"])
