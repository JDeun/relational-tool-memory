"""BANYAN. Verify fixed policies by summing complete seven-port error patterns."""

import json
import sys
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path

from rtm_repair_memodaydory_maple import wiring

S = (-1, 1)
RATES = (27, 29, 30, 26, 27, 28, 30)


def atoms(seed, q):
    hw = wiring(seed)
    total = 0
    out = []
    for r, x, y, g in product(S, repeat=4):
        ps = 3 if r < 0 else 5
        control = (q.numerator if r > 0 else q.denominator - q.numerator) * (
            ps if g > 0 else 16 - ps
        )
        src = (x if r > 0 else x * g, y if r < 0 else y * g, x * y * g, x, y, x * y, r)
        for errors in product(S, repeat=7):
            prob = control * prod(
                v if e > 0 else 32 - v for v, e in zip(RATES, errors, strict=True)
            )
            obs = tuple(
                src[j] * errors[j] * s for j, s in zip(hw.order, hw.signs, strict=True)
            )
            abc = sum((v > 0) * k for k, v in zip((4, 2, 1), obs[:3], strict=True))
            out.append((abc, obs[3:], (x, y, x * y), prob))
            total += prob
    if total != q.denominator * 4 * 16 * 32**7:
        raise ArithmeticError("incorrect normalization")
    return out, total


def histogram(pos, total, n):
    masses = [1]
    for _ in range(n):
        a = [0] * (len(masses) + 1)
        for j, mass in enumerate(masses):
            a[j] += (total - pos) * mass
            a[j + 1] += pos * mass
        masses = a
    if sum(masses) != total**n:
        raise ArithmeticError("normalization of calibration counts")
    return masses


def follow(tree, obs):
    i = 0
    used = set()
    while tree[i] in "4567":
        port = int(tree[i]) - 4
        if port in used or len(used) >= 2:
            raise ValueError("repeated or excessive query")
        used.add(port)
        i = 2 * i + 1 + int(obs[port] == 1)
    if tree[i] not in "0123":
        raise ValueError("unreachable terminal")
    x, y = tuple(product(S, repeat=2))[int(tree[i])]
    return (x, y, x * y), len(used)


def audit(device, q):
    rows, total = atoms(device["device"], F(q))
    pos = sum(m for _, obs, _, m in rows if obs[device["port"]] > 0)
    hist = histogram(pos, total, 15)
    denominator = total * sum(hist)
    count = 0
    cache = {}
    for name, policy in device["policies"].items():
        totals = [0] * 5
        for branch, weight in zip(policy, hist, strict=True):
            key = tuple(branch)
            if key not in cache:
                vals = [0] * 5
                for abc, obs, truth, mass in rows:
                    pred, n = follow(branch[abc], obs)
                    for j in range(3):
                        if pred[j] == truth[j]:
                            vals[j] += mass
                    vals[3] += mass * (truth == pred)
                    vals[4] += mass * n
                cache[key] = vals
            totals = [v + weight * w for v, w in zip(totals, cache[key], strict=True)]
        x, y, z, hit, calls = [F(v, denominator) for v in totals]
        record = device["conditions"][q][name]
        targets = [
            *record["qhit"],
            record["hit"],
            record["joint"],
            record["calls"],
            record["net"],
        ]
        if [x, y, z, (x + y + z) / 3, hit, calls, hit - calls / 64] != list(
            map(F, targets)
        ):
            raise ArithmeticError("policy score mismatch")
        count += len(targets)
    if count != 63:
        raise ValueError("missing comparisons")
    return {
        "device": device["device"],
        "q": q,
        "comparisons": count,
        "atoms": len(rows),
        "distinct": len(cache),
    }


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            [audit(device, q) for device in data for q in ("1/4", "3/4")],
            sort_keys=True,
        )
    )
