"""FREESIA. Integrate frozen tool policies over the four latent states."""

import json
import sys
from itertools import product
from math import fsum, isclose
from pathlib import Path

SIGNS = (-1, 1)
STATES = tuple(product(SIGNS, repeat=2))
METHODS = ("joint", "high", "product", "zero", "reverse")
FEE = 1 / 32
FIELDS = ("hit", "call", "R", "C", "net", "stop_hit", "gain_hit", "gain_net")


def strategies():
    """Include both constant answers even when a tool is requested."""
    for axis in (0, 1, 2):
        for answers in product(SIGNS, repeat=1 + int(axis > 0)):
            yield (
                axis,
                tuple(answers[int(axis > 0 and rc[axis - 1] > 0)] for rc in STATES),
            )


PLANS = tuple(strategies())


def reference(law, f):
    a, b, c = law
    x, y, z = f
    if not isclose(fsum(map(abs, f)), 1, abs_tol=1e-12, rel_tol=0):
        raise ValueError("expected unit L1 context")
    mass = [(1 + a * r + b * t + c * r * t) / 4 for r, t in STATES]
    if min(mass) < 0 or not isclose(fsum(mass), 1):
        raise ValueError("invalid joint distribution")
    # For each state store P(state,Y=-) and P(state,Y=+).
    pairs = []
    for p, (r, t) in zip(mass, STATES, strict=True):
        m = x * r + y * t + z * r * t
        pairs.append((p * (1 - m) / 2, p * (1 + m) / 2))

    def hit(plan):
        return fsum(row[d > 0] for d, row in zip(plan, pairs, strict=True))

    optimum = max(hit(plan) - FEE * (axis != 0) for axis, plan in PLANS)
    scores = (x * a + y * b + z * c, x + y * c + z * b, x * c + y + z * a)
    ceiling = max((1 + abs(v)) / 2 - FEE * (i != 0) for i, v in enumerate(scores))
    if not isclose(optimum, ceiling, rel_tol=0, abs_tol=1e-12):
        raise ArithmeticError("contingent policy and three scores disagree")
    # Frozen code 2*action + sign bit selects a signed direction.
    hits = tuple(
        hit(tuple(d * (1, r, t)[axis] for r, t in STATES))
        for axis in range(3)
        for d in SIGNS
    )
    return hits, optimum


def score(codes, stops, refs):
    if set(codes) - set("012345") or set(stops) - set("01"):
        raise ValueError("bad action or orientation")
    if len(codes) != len(refs) or len(stops) != len(refs) or not refs:
        raise ValueError("wrong context count")
    n = len(refs)
    correct = []
    initial = []
    requests = [0, 0, 0]
    for code, base, (hits, best) in zip(codes, stops, refs, strict=True):
        idx = int(code)
        axis = idx // 2
        if not axis and base != code:
            raise ValueError("stop orientation changed without a query")
        if hits[idx] - FEE * (axis != 0) > best + 1e-12:
            raise ArithmeticError("policy exceeds oracle")
        requests[axis] += 1
        correct.append(hits[idx])
        initial.append(hits[int(base)])
    hit = fsum(correct) / n
    stop = fsum(initial) / n
    call = (n - requests[0]) / n
    net = hit - FEE * call
    return (
        hit,
        call,
        requests[1] / n,
        requests[2] / n,
        net,
        stop,
        hit - stop,
        net - stop,
    )


def aggregate(rows):
    return tuple(fsum(col) / len(rows) for col in zip(*rows, strict=True))


def small(row):
    return [round(x, 12) for x in row]


def groups(records, key):
    return {
        str(value): [i for i, r in enumerate(records) if key(r) == value]
        for value in sorted({key(r) for r in records})
    }


def summarize(values, partitions):
    report = {"mean": small(aggregate(values))}
    for name, parts in partitions.items():
        report[name] = {
            k: small(aggregate([values[i] for i in indices]))
            for k, indices in parts.items()
        }
    return report


def margins(joint, control, devices):
    gaps = {
        k: fsum(joint[i][4] - control[i][4] for i in ids) / len(ids)
        for k, ids in devices.items()
    }
    total = fsum(gaps.values())
    lowest = min((total - v) / (len(gaps) - 1) for v in gaps.values())
    return {
        "mean": round(total / len(gaps), 12),
        "min_drop": round(lowest, 12),
        "losses": sorted(int(k) for k, v in gaps.items() if v < 0),
        "strict_drop": lowest > 0,
    }


def evaluate(lotus, dahlia, heather):
    records = lotus["truth"]
    contexts = dahlia["contexts"]
    if len(contexts) != 512 or len(records) != 96:
        raise ValueError("expected 512 contexts and 96 histories")
    parts = {
        "device": groups(records, lambda r: r["device"]),
        "c": groups(records, lambda r: float(r["moments"][2])),
        "source": groups(records, lambda r: r["direction"]),
        "c_source": groups(records, lambda r: (float(r["moments"][2]), r["direction"])),
    }
    if len(parts["device"]) != 12:
        raise ValueError("missing device")
    cache = {}
    oracle = {}
    for key, ids in parts["device"].items():
        laws = {tuple(records[i]["moments"]) for i in ids}
        if (
            len(laws) != 1
            or len(ids) != 8
            or any(sum(records[i]["direction"] == s for i in ids) != 4 for s in SIGNS)
        ):
            raise ValueError("invalid device or source stratum")
        (law,) = laws
        refs = [reference(law, f) for f in contexts]
        cache[key] = refs
        oracle[key] = fsum(best for _, best in refs) / len(refs)
    result = {}
    for budget in ("16", "64"):
        rows = {}
        for m in METHODS:
            codes = heather["predictions"][budget][m]
            stops = heather["stops"][budget][m]
            rows[m] = [
                score(code, base, cache[str(record["device"])])
                for record, code, base in zip(records, codes, stops, strict=True)
            ]
        result[budget] = {
            "methods": {m: summarize(values, parts) for m, values in rows.items()},
            "joint_margin": {
                m: margins(rows["joint"], rows[m], parts["device"]) for m in METHODS[1:]
            },
        }
    return {
        "fields": FIELDS,
        "fee": FEE,
        "devices": len(cache),
        "contexts": len(contexts),
        "histories": len(records),
        "oracle_net": round(fsum(oracle.values()) / len(oracle), 12),
        "oracle_by_device": {k: round(v, 12) for k, v in oracle.items()},
        "oracle_checks": len(cache) * len(contexts),
        "budgets": result,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
