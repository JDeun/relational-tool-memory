"""EPHEMERIS. Exact one-check policies and loss from fixed default boundaries."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, pairwise, product

BITS = (0, 1)
KINDS = ("F", "Z", "joint")
DEFAULT = (Q(1, 8), Q(2, 3))
COST = Q(1, 128)


def event(p, h, noise):
    for f, n in product(BITS, repeat=2):
        e = h ^ n
        yield f, f ^ e, e, (p if f else 1 - p) * (noise if n else 1 - noise)


def law(noise, edge_mass, t):
    """Joint law of probe Z,E and target F,Z. Only H's mixing weight uses t."""
    masses = defaultdict(Q)
    for p, d in ((Q(1, 8), 1), (Q(1, 2), -2), (Q(7, 8), 1)):
        weight = Q(edge_mass, 2) if d == 1 else 1 - edge_mass
        flip = Q(1, 2) + t * Q(d, 4)
        for h in BITS:
            prior = weight * (flip if h else 1 - flip)
            events = list(event(p, h, noise))
            for (_, z, e, a), (f, report, _, b) in product(events, repeat=2):
                masses[z, e, f, report] += prior * a * b
    if sum(masses.values()) != 1 or min(masses.values()) < 0:
        raise ArithmeticError("invalid predictive law")
    return masses


def reward(kind, answer, f, z):
    if kind == "joint":
        fact, report = answer[0] == str(f), answer[1] == str(z)
        return Q(fact + report + 2 * (fact and report), 4)
    return int(answer == str(f if kind == "F" else z))


def policies(kind, laws):
    """Ordered net values a + bt from the endpoint laws at -1 and +1."""
    lines = {}
    answers = ("00", "01", "10", "11") if kind == "joint" else ("0", "1")
    for action in ("stop", "Z", "E"):
        for choices in product(answers, repeat=1 if action == "stop" else 2):
            values = []
            for masses in laws:
                net = Q(0) if action == "stop" else -COST
                for (z, e, f, report), mass in masses.items():
                    index = {"stop": 0, "Z": z, "E": e}[action]
                    net += mass * reward(kind, choices[index], f, report)
                values.append(net)
            lo, hi = values
            lines[action + " " + "/".join(choices)] = ((hi + lo) / 2, (hi - lo) / 2)
    return lines


def value(line, t):
    return line[0] + line[1] * t


def choose(lines, t):
    # max keeps the first policy at a tie, including coincident lines.
    return max(lines, key=lambda name: value(lines[name], t))


def cells(cuts):
    """Separate each point from both neighboring open intervals."""
    points = sorted(cuts)
    yield points[0], points[0]
    for lo, hi in pairwise(points):
        yield lo, hi
        yield hi, hi


def extend(regions, lo, hi, **fields):
    point = lo == hi
    if regions:
        prev = regions[-1]
        if (
            prev["hi"] == lo
            and (point or prev["include_hi"])
            and all(prev[k] == v for k, v in fields.items())
        ):
            prev.update(hi=hi, include_hi=point)
            return
    regions.append(dict(lo=lo, hi=hi, include_lo=point, include_hi=point, **fields))


def envelope(lines):
    cuts = {Q(-1), Q(1)}
    for (a, b), (c, d) in combinations(lines.values(), 2):
        if b != d:
            crossing = Q(c - a, b - d)
            if -1 < crossing < 1:
                cuts.add(crossing)
    regions = []
    for lo, hi in cells(cuts):
        name = choose(lines, (lo + hi) / 2)
        a, b = lines[name]
        extend(regions, lo, hi, policy=name, intercept=a, slope=b)
    if sum(r["hi"] - r["lo"] for r in regions) != 2:
        raise ArithmeticError("incomplete envelope")
    return regions


def compare(lines, default):
    optimal = envelope(lines)
    cuts = {r[k] for r in optimal + envelope(default) for k in ("lo", "hi")}
    losses = []
    peak = None
    for lo, hi in cells(cuts):
        mid = (lo + hi) / 2
        best, fixed = choose(lines, mid), choose(default, mid)

        # Evaluate both complete policies under the changed law. On an open
        # cell the gap is affine, so a zero inside implies an identically zero gap.
        left = value(lines[best], lo) - value(lines[fixed], lo)
        right = value(lines[best], hi) - value(lines[fixed], hi)
        if min(left, right) < 0:
            raise ArithmeticError("negative loss")
        if max(left, right) > 0:
            extend(losses, lo, hi)
        if left == right:
            candidate = (left, True, mid, "at")
        elif left > right:
            candidate = (left, False, lo, "from_right")
        else:
            candidate = (right, False, hi, "from_left")
        if peak is None or candidate[:2] > peak[:2]:
            peak = candidate
            witness = {"t": peak[2], "side": peak[3], "optimal": best, "default": fixed}
    return {
        "intervals": optimal,
        "loss_intervals": losses,
        "loss_length": sum((r["hi"] - r["lo"] for r in losses), Q(0)),
        "loss_supremum": peak[0],
        "loss_attained": peak[1],
        "max_loss": peak[0] if peak[1] else None,
        "witness": witness,
    }


def study():
    default_laws = [law(*DEFAULT, t) for t in (-1, 1)]
    defaults = {kind: policies(kind, default_laws) for kind in KINDS}
    rows = []
    for noise, edge_mass in product(
        (Q(0), Q(1, 16), Q(1, 8), Q(1, 4), Q(3, 8)), (Q(1, 3), Q(2, 3), Q(5, 6))
    ):
        laws = [law(noise, edge_mass, t) for t in (-1, 1)]
        for kind in KINDS:
            lines = policies(kind, laws)
            rows.append(
                dict(
                    noise=noise,
                    edge_mass=edge_mass,
                    kind=kind,
                    candidates=len(lines),
                    **compare(lines, defaults[kind]),
                )
            )
    return {
        "study": "EPHEMERIS",
        "default": {"noise": DEFAULT[0], "edge_mass": DEFAULT[1]},
        "cost": COST,
        "policy_labels": "action and answers for outcomes 0/1 or one stop answer, joint bits FZ",
        "value": "net = intercept + slope * t",
        "loss": "optimal net minus net of default action and answers at the same t",
        "loss_length": "length of strict positive loss within [-1,1], without weighting",
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, sort_keys=True, default=str))
