"""Factor the population risk of a frozen FERRY decision, without realized test outcomes."""

import hashlib
import json
import math
import sys
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from rtm_repair_memodaydory_ferry_exact import enumerate_scores


def observe(m, err, z):
    likelihood = 1 - err if z else err
    mass = m * likelihood + (1 - m) * (1 - likelihood)
    return mass, m * likelihood / mass


def combine(lane, m, k, updated):
    pair = list(m)
    pair[k] = updated
    return (1 - lane) * pair[0] + lane * pair[1]


def parts(m, t, k, p, direct, estimate, error, anchor):
    """The two signed terms hold the action fixed. They need not be positive."""
    noise = F(1, 5) if isinstance(t, F) else 0.2
    variance = [9 * s * s * (1 - s) ** 2 / ((1 + 3 * s) * (4 - 3 * s)) for s in m]
    gains = [(1 - t) ** 2 * variance[0], t * t * variance[1]]
    mean = (1 - t) * m[0] + t * m[1]
    floor = mean * (1 - mean) - max(gains)
    choice = max(gains) - gains[k]
    separation = (m[1] - m[0]) ** 2 + variance[k]
    language = separation * (direct - t) ** 2
    transport = separation * (p - t) ** 2 - language
    brier = accuracy = calibration = 0
    for z in range(2):
        mass, post = observe(m[k], noise, z)
        true = combine(t, m, k, post)
        exact = combine(p, m, k, post)
        guessed = combine(p, estimate, k, observe(estimate[k], error, z)[1])
        calibration += mass * ((guessed - true) ** 2 - (exact - true) ** 2)
        if anchor:
            true, guessed = 1 - true, 1 - guessed
        brier += mass * (true * (1 - guessed) ** 2 + (1 - true) * guessed**2)
        boundary = F(1, 2) if isinstance(t, F) else 0.5 + 1e-14
        accuracy += mass * (true if guessed > boundary else 1 - true)
    residue = floor + choice + language + transport + calibration - brier
    if abs(residue) > (0 if isinstance(t, F) else 1e-12):
        raise ArithmeticError("Missing error component")
    return {
        "floor": floor,
        "choice": choice,
        "language": language,
        "transport": transport,
        "calibration": calibration,
        "brier": brier,
        "accuracy": accuracy,
    }


def verify():
    total = 0
    for a, b, k, role, anchor in product(
        range(1, 7), range(1, 7), range(2), range(5), range(2)
    ):
        m = F(a, 7), F(b, 7)
        t = F(role, 4)
        d = F(b, 8)
        p = F(a + 1, 9)
        estimate = (F(b + 1, 9), F(a + 1, 10))
        error = F(1 + anchor, 7)
        exact = enumerate_scores(m, t, k, p, estimate, error, anchor)
        result = parts(m, t, k, p, d, estimate, error, anchor)
        if any(result[name] != exact[name] for name in ("brier", "accuracy")):
            raise ArithmeticError("Joint probability check failed")
        total += 1
    return total


def context(row, offset, law):
    counts = [sum(a[2] ^ b[2] for a, b in lane) for lane in row["old"]]
    m = tuple((1 + c) / 7 for c in counts)
    estimate = tuple(float(law[c]) for c in counts)
    role = offset % 6 // 2
    mapping = row["binding"][0] ^ row["binding"][1] ^ (offset // 12)
    t = (1 + sum(row["requests"])) / 8 if role == 2 else float(role)
    if mapping:
        t = 1 - t
    tags = ["all", ("en", "ko")[offset % 2], ("archive", "preview", "ambiguous")[role]]
    if role != 2:
        tags.append("explicit")
    return m, t, estimate, row["anchor"][2], tags


def group(rows, law, error, actions, p, direct):
    cells = defaultdict(list)
    if len(rows) != 128 or not len(actions) == len(p) == len(direct) == 3072:
        raise ValueError("Incomplete risk population")
    for i, (c, x, y) in enumerate(zip(actions, p, direct, strict=True)):
        m, t, estimate, anchor, tags = context(rows[i // 24], i % 24, law)
        result = parts(m, t, int(c), float(x), float(y), estimate, error, anchor)
        for tag in tags:
            cells[tag].append(result)
    return {
        tag: {
            name: math.fsum(r[name] for r in records) / len(records)
            for name in records[0]
        }
        for tag, records in cells.items()
    }


def audit(src, dest):
    import numpy as np
    from rtm_repair_memodaydory_ferry_grade import CHOICE_ARMS, SEEDS

    manifest = {
        name: digest
        for digest, name in (
            s.split() for s in (src / "policy.sha256").read_text().splitlines()
        )
    }
    for path in (dest / "policy.npz", dest / "policy.json", src / "choices.json"):
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[path.name]:
            raise ValueError("Unsealed policy")
    if (
        hashlib.sha256((src / "history.json").read_bytes()).hexdigest()
        != json.loads((dest / "policy.json").read_text())["inputs"]["history.json"]
    ):
        raise ValueError("History mismatch")
    rows = json.loads((src / "history.json").read_text())["validation"]
    choices = json.loads((src / "choices.json").read_text())
    output = {"checked": verify(), "seeds": {}}
    with np.load(dest / "policy.npz", allow_pickle=False) as states:
        law = states["law"]
        error = float(states["noise"])
        for seed in SEEDS:
            direct = states[seed + "_mix_direct"]
            output["seeds"][seed] = {
                arm: group(
                    rows,
                    law,
                    error,
                    choices[seed][arm],
                    states[seed + "_mix_" + arm],
                    direct,
                )
                for arm in CHOICE_ARMS
            }
    with (dest / "expectation.json").open("x") as fp:
        json.dump(output, fp, indent=2, sort_keys=True, allow_nan=False)
        fp.write("\n")
    print("completed expectation", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["verify"]:
        print(verify())
    else:
        audit(*map(Path, sys.argv[1:]))
