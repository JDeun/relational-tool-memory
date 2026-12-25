"""MIRROR. Quantify an orientation inconsistency without reading any labels."""

import hashlib
import json
import math
import sys
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path

ARMS = ("internal", "late", "direct", "linear", "joint", "folded")


def penalty(m, k, p, q):
    d = (p + q - 1) ** 2 / 4
    x = m[k]
    v = 9 * x * x * (1 - x) ** 2 / ((1 + 3 * x) * (4 - 3 * x))
    return d * ((m[1] - m[0]) ** 2 + v)


def exact(m, k, t, p):
    # Score the projection and the two original weights on an artificial grid only.
    risk = 0
    for z in (0, 1):
        hit = m[k] * F(1 + 3 * z, 5)
        miss = (1 - m[k]) * F(4 - 3 * z, 5)
        mu = list(m)
        mu[k] = hit / (hit + miss)
        true = mu[0] * (1 - t) + mu[1] * t
        predicted = mu[0] * (1 - p) + mu[1] * p
        risk += (hit + miss) * (true * (1 - predicted) ** 2 + (1 - true) * predicted**2)
    return risk


def verify():
    cases = 0
    for i, j, k in product(range(1, 7), range(1, 7), range(2)):
        m = F(i, 7), F(j, 7)
        for t, p, q in product((F(n, 4) for n in range(5)), repeat=3):
            a = (1 + p - q) / 2
            old = (exact(m, k, t, p) + exact(m, k, 1 - t, q)) / 2
            new = (exact(m, k, t, a) + exact(m, k, 1 - t, 1 - a)) / 2
            if old - new != penalty(m, k, p, q):
                raise ArithmeticError("Complement penalty mismatch")
            cases += 1
    return cases


def aggregate(hist, actions, prob, role):
    cells = defaultdict(list)
    if (
        len(hist) != 128
        or len(prob) != 7168
        or len(actions) != 7168
        or (role is not None and len(role) != 7168)
    ):
        raise ValueError("Panel mismatch")
    for w, row in enumerate(hist):
        m = tuple((1 + sum(x[2] ^ y[2] for x, y in rows)) / 7 for rows in row["old"])
        n = sum(a ^ b for a, b in row["links"])
        for j in range(14):
            a = w * 56 + j
            b = a + 28
            p, q = float(prob[a]), float(prob[b])
            if not (0 <= p <= 1 and 0 <= q <= 1):
                raise ValueError("Out of range")
            agree = actions[a] == actions[b]
            if actions[a] not in "01" or actions[b] not in "01":
                raise ValueError("Invalid action")
            # Affine readouts for both direct classifiers are identical
            # across link inversions by construction.
            switch = int(role is not None and role[a] != role[b])
            rec = {
                "lanePenalty": (p + q - 1) ** 2 / 4,
                "defect": abs(p + q - 1),
                "sameSide": int((p - 0.5) * (q - 0.5) > 0),
                "tie": int(p == 0.5 or q == 0.5),
                "roleChanges": switch,
                "sameAction": int(agree),
                "fix0": penalty(m, 0, p, q),
                "fix1": penalty(m, 1, p, q),
                "common": penalty(m, int(actions[a]), p, q) if agree else 0,
            }
            for tag in (
                "all",
                ("plain", "correction", "negation", "unspecified")[j // 4],
                "unanimous" if n in (0, 3) else "split",
            ):
                cells[tag].append(rec)
    out = {}
    for tag, group in cells.items():
        v = {"pairs": len(group)}
        for key in group[0]:
            if key in ("sameSide", "tie", "roleChanges", "sameAction"):
                v[key] = sum(r[key] for r in group)
            elif key == "common":
                cnt = sum(r["sameAction"] for r in group)
                v[key] = math.fsum(r[key] for r in group) / cnt if cnt else None
            else:
                v[key] = math.fsum(r[key] for r in group) / len(group)
        out[tag] = v
    return out


def audit(src, root):
    import numpy as np

    seals = {
        f: h
        for h, f in (
            s.split() for s in (src / "policy.sha256").read_text().splitlines()
        )
    }
    for path in (root / "policy.npz", root / "policy.json", src / "choices.json"):
        if hashlib.sha256(path.read_bytes()).hexdigest() != seals[path.name]:
            raise ValueError("Stale policy")
    path = src / "history.json"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != json.loads((root / "policy.json").read_text())["inputs"]["history.json"]
    ):
        raise ValueError("Unexpected ledger")
    hist = json.loads(path.read_text())["validation"]
    choices = json.loads((src / "choices.json").read_text())
    result = {"checked": verify(), "seeds": {}}
    with np.load(root / "policy.npz", allow_pickle=False) as state:
        for seed in ("992501", "992502"):
            summary = {}
            for arm in ARMS:
                role = (
                    None
                    if arm in ("linear", "direct")
                    else state[seed + "_role_" + arm].argmax(1)
                )
                summary[arm] = aggregate(
                    hist, choices[seed][arm], state[seed + "_mix_" + arm], role
                )
            result["seeds"][seed] = summary
    with (root / "mirror.json").open("x") as out:
        json.dump(result, out, sort_keys=True, allow_nan=False, indent=2)
        out.write("\n")
    print("completed mirror", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        print(verify())
    else:
        audit(*map(Path, sys.argv[1:]))
