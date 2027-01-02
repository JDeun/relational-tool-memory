"""QUAY conditional expectations from sealed actions, without revealed probes or test labels."""

import hashlib
import json
import math
import sys
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from rtm_repair_memodaydory_ferry_risk import combine, observe, parts
from rtm_repair_memodaydory_quay_exact import enumerate_scores
from rtm_repair_memodaydory_quay_grade import CHOICE_ARMS, SEEDS


def actual_lane(count, role):
    if type(count) is not int or count not in range(4):
        raise ValueError("Expected a three-vote count")
    a = 3**count
    b = 3 ** (3 - count)
    return (a * (1 - role) + b * role) / (a + b)


def fit_accuracy(estimated, error, k, p):
    result = 0
    for z in (0, 1):
        mass, post = observe(estimated[k], error, z)
        q = combine(p, estimated, k, post)
        result += mass * max(q, 1 - q)
    return result


def scores(m, t, k, p, d, upper, estimate, error, anchor):
    row = parts(m, t, k, p, d, estimate, error, anchor)
    x = m[k]
    var = 9 * x * x * (1 - x) ** 2 / ((1 + 3 * x) * (4 - 3 * x))
    row["link"] = ((m[0] - m[1]) ** 2 + var) * (upper - t) ** 2
    row["language"] -= row["link"]
    row["readChange"] = row.pop("transport")
    return row


def compare(m, t, k, p, d, u, estimate, error, anchor, direct_k):
    def evaluate(c, lane):
        return scores(m, t, c, lane, d, u, estimate, error, anchor)

    out = evaluate(k, p)
    fixed = evaluate(direct_k, p)
    alternative = int(
        fit_accuracy(estimate, error, 1, p) - fit_accuracy(estimate, error, 0, p)
        > 1e-14
    )
    acc = evaluate(alternative, p)
    out.update(
        {
            "atDirectAccuracy": fixed["accuracy"],
            "atDirectBrier": fixed["brier"],
            "changedCheck": int(k != direct_k),
            "accuracyCheckDiff": int(k != alternative),
            "accuracyCheckAccuracy": acc["accuracy"],
            "accuracyCheckBrier": acc["brier"],
        }
    )
    return out


def verify():
    total = 0
    for a, b, n, r, k, anchor in product(
        range(1, 7), range(1, 7), range(4), range(5), range(2), range(2)
    ):
        m = (F(a, 7), F(b, 7))
        role = F(r, 4)
        t = actual_lane(n, role)
        p = F(1 + a, 9)
        estimate = (F(b + 1, 9), F(a + 1, 10))
        error = F(1 + anchor, 7)
        exact = enumerate_scores(m, n, role, k, p, estimate, error, anchor)
        row = scores(m, t, k, p, F(b, 8), F(1 + n, 5), estimate, error, anchor)
        if (
            exact["actualLane"] != t
            or exact["fitAccuracy"] != fit_accuracy(estimate, error, k, p)
            or any(row[name] != exact[name] for name in ("accuracy", "brier"))
            or sum(
                row[name]
                for name in (
                    "floor",
                    "choice",
                    "link",
                    "language",
                    "readChange",
                    "calibration",
                )
            )
            != row["brier"]
        ):
            raise ArithmeticError("Mismatch with independent enumeration")
        total += 1
    return total


def context(record, index, law):
    counts = [sum(pair[0][2] ^ pair[1][2] for pair in lane) for lane in record["old"]]
    m = tuple((1 + n) / 7 for n in counts)
    estimated = tuple(float(law[n]) for n in counts)
    count = sum(a ^ b for a, b in record["links"])
    if index // 28:
        count = 3 - count
    prompt = index % 14 // 2
    r = (1 + sum(record["requests"])) / 8 if prompt == 6 else float(prompt % 2)
    tags = [
        "all",
        ("en", "ko")[index % 2],
        ("plain", "correction", "negation", "unspecified")[prompt // 2],
        "unanimous" if count in (0, 3) else "split",
    ]
    if prompt < 6:
        tags.append("explicit")
    return m, actual_lane(count, r), estimated, record["anchor"][2], tags


def group(contexts, actions, policy, direct, upper, other, error):
    cells = defaultdict(list)
    if len(contexts) != 7168:
        raise ValueError("Missing contexts")
    for info, k, p, d, u, j in zip(
        contexts, actions, policy, direct, upper, other, strict=True
    ):
        m, t, estimate, anchor, tags = info
        record = compare(
            m, t, int(k), float(p), float(d), float(u), estimate, error, anchor, int(j)
        )
        for tag in tags:
            cells[tag].append(record)
    return {
        tag: {name: math.fsum(r[name] for r in group) / len(group) for name in group[0]}
        for tag, group in cells.items()
    }


def audit(src, root):
    import numpy as np

    manifest = {
        name: digest
        for digest, name in (
            s.split() for s in (src / "policy.sha256").read_text().splitlines()
        )
    }
    for file in (root / "policy.npz", root / "policy.json", src / "choices.json"):
        if hashlib.sha256(file.read_bytes()).hexdigest() != manifest[file.name]:
            raise ValueError("Unsealed input")
    if (
        hashlib.sha256((src / "history.json").read_bytes()).hexdigest()
        != json.loads((root / "policy.json").read_text())["inputs"]["history.json"]
    ):
        raise ValueError("Changed ledger")
    history = json.loads((src / "history.json").read_text())["validation"]
    actions = json.loads((src / "choices.json").read_text())
    output = {"checked": verify(), "seeds": {}}
    with np.load(root / "policy.npz", allow_pickle=False) as z:
        law = z["law"]
        error = float(z["noise"])
        contexts = [context(row, j, law) for row in history for j in range(56)]
        for seed in SEEDS:
            d = z[seed + "_mix_direct"]
            u = z[seed + "_mix_upper"]
            output["seeds"][seed] = {
                arm: group(
                    contexts,
                    actions[seed][arm],
                    z[seed + "_mix_" + arm],
                    d,
                    u,
                    actions[seed]["direct"],
                    error,
                )
                for arm in CHOICE_ARMS
            }
    with (root / "expectation.json").open("x") as f:
        json.dump(output, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")
    print("completed expectation", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        print(verify())
    else:
        audit(*map(Path, sys.argv[1:]))
