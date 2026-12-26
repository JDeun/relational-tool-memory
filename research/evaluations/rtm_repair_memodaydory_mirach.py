"""MIRACH. Distinguish transient causes from transient logging errors."""

import json
from fractions import Fraction as Q
from itertools import pairwise, product

import rtm_repair_memodaydory_zenith as z


def _blank(length):
    if not 1 <= length <= 8:
        raise ValueError("expected 1..8 observations")
    return {w: {t: [(0, 0)] * (1 << length) for t in ("now", "next")} for w in "PR"}


def _add(rows, i, u, d):
    a, b = rows[i]
    rows[i] = a + u, b + d


def laws(length):
    """Couple observations by sharing S, J and sensor noise. Oldest bit first.

    Each output pair is joint mass of the observed word and T=+1 or -1.
    The common denominator includes a transition and J after the final bit.
    """
    out = _blank(length)
    for h in (1, 7):
        prior = [(1, 1)]
        for step in range(length):
            after = []
            for u, d in prior:
                for bit in (0, 1):
                    good, bad = (49, 37) if bit else (1, 13)
                    # Under P the transient flips the target. Under R it only
                    # flips the sensor input. In both, V=S*J.
                    pu = (3 * u + d) * good
                    pd = (u + 3 * d) * bad
                    ru = u * (3 * good + bad)
                    rd = d * (good + 3 * bad)
                    if pu + pd != ru + rd:
                        raise ArithmeticError("observation coupling")
                    a = (8 - h) * ru + h * rd
                    b = h * ru + (8 - h) * rd
                    i = len(after)
                    after.append((a, b))
                    if step == length - 1:
                        _add(out["P"]["now"], i, 32 * pu, 32 * pd)
                        _add(out["R"]["now"], i, 32 * ru, 32 * rd)
                        _add(out["P"]["next"], i, 3 * a + b, a + 3 * b)
                        _add(out["R"]["next"], i, 4 * a, 4 * b)
            prior = after
    return out


def path_laws(length):
    """Enumerate nominal paths independently, marginalizing earlier transients."""
    out = _blank(length)
    for path in product((1, -1), repeat=length):
        switches = sum(a != b for a, b in pairwise(path))
        for h in (1, 7):
            weight = h**switches * (8 - h) ** (length - 1 - switches)
            prefix = [weight]
            for s in path[:-1]:
                one = 4 * (43 + 3 * s)
                prefix = [mass * m for mass in prefix for m in (200 - one, one)]
            s = path[-1]
            for i, mass in enumerate(prefix):
                for bit in (0, 1):
                    word = 2 * i + bit
                    # Under P, choosing the final target first fixes J.
                    pu = mass * (3 if s == 1 else 1) * (49 if bit else 1)
                    pd = mass * (1 if s == 1 else 3) * (37 if bit else 13)
                    _add(out["P"]["now"], word, 32 * pu, 32 * pd)
                    # Under R the unobserved J affects only the emission.
                    one = 43 + 3 * s
                    x = 4 * mass * (one if bit else 50 - one)
                    ru, rd = (x, 0) if s == 1 else (0, x)
                    _add(out["R"]["now"], word, 32 * ru, 32 * rd)
                    if pu + pd != x:
                        raise ArithmeticError("marginalized transient")
                    u = 8 - h if s == 1 else h
                    _add(out["R"]["next"], word, x * 4 * u, x * 4 * (8 - u))
                    _add(out["P"]["next"], word, x * (8 + 2 * u), x * (24 - 2 * u))
    return out


def score(book, mass, beliefs):
    """Evaluate decisions under the true law, charging F's internal checks."""
    total = sum(map(sum, mass))
    hits = brier = 0
    perf = [0] * 4
    for (u, d), q in zip(mass, beliefs, strict=True):
        hits += u if q >= Q(1, 2) else d
        brier += u * (1 - q) ** 2 + d * q**2
        for i, value in enumerate(book.evaluate(q, Q(u, u + d))):
            perf[i] += (u + d) * value
    h, checks, audit, net = (v / total for v in perf)
    if h - (1 + checks + audit) / 128 != net:
        raise ArithmeticError("cost")
    return {
        "cause": Q(hits, total),
        "brier": brier / total,
        "H": h,
        "checks": checks,
        "audit": audit,
        "net": net,
    }


def compare(book, data, t, n):
    rows = {w: data[w][t] for w in "PR"}
    amounts = [sum(pair) for pair in rows["P"]]
    total = sum(amounts)
    if total != 4 * 8 ** (n - 1) * 200**n * 32 or amounts != list(map(sum, rows["R"])):
        raise ArithmeticError("unequal word laws")
    q = {w: [Q(u, u + d) for u, d in rows[w]] for w in "PR"}
    q["mix"] = [(a + b) / 2 for a, b in zip(q["P"], q["R"], strict=True)]
    gap = [abs(a - b) for a, b in zip(q["P"], q["R"], strict=True)]
    flips = [
        i
        for i in range(len(amounts))
        if (q["P"][i] >= Q(1, 2)) != (q["R"][i] >= Q(1, 2))
    ]
    result = {}
    for true, wrong in (("P", "R"), ("R", "P")):
        scores = {
            key: score(book, rows[true], q[w])
            for key, w in (("own", true), ("wrong", wrong), ("mix", "mix"))
        }
        for alt in ("wrong", "mix"):
            regret = scores["own"]["net"] - scores[alt]["net"]
            if regret < 0:
                raise ArithmeticError("negative oracle regret")
            scores[alt]["loss_mu"] = 10**6 * regret
        result[true] = scores

    def example(i):
        return {
            "word": format(i, f"0{n}b"),
            "mass": Q(amounts[i], total),
            "P": q["P"][i],
            "R": q["R"][i],
        }

    return {
        **result,
        "joint_tv": sum(w * delta for w, delta in zip(amounts, gap, strict=True))
        / total,
        "max_gap": example(max(range(len(amounts)), key=gap.__getitem__)),
        "flips": len(flips),
        "flip_mass": Q(sum(amounts[i] for i in flips), total),
        "opposite": example(max(flips, key=gap.__getitem__)) if flips else None,
    }


def study():
    book = z.compile_book()
    report = {}
    for n in range(1, 9):
        data = laws(n)
        if data != path_laws(n):
            raise ArithmeticError("independent enumeration")
        report[n] = {
            "observation_tv": 0,
            "explanation_hit": Q(1, 2),
            "coupled_target_disagreement": Q(1, 4),
            **{t: compare(book, data, t, n) for t in ("now", "next")},
        }
    return report


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
