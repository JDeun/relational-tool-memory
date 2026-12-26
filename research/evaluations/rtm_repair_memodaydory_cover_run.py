"""Retrospective, finite identifiability check on sealed CSV responses."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_triple_run as source
from rtm_repair_memodaydory_cover_plan import GOALS, SIZES, Cover, revised, tables
from rtm_repair_memodaydory_cover_reference import depths

REG = "f75d82fdca8da23b572b1bd7ef7900bf5d9ce532"
LOG = "9a66fa6329766d13e7d2db8b3c8d7e5d2eb4c323a6d2faad2994d4aceeaed602"
TABLE = "36653720c94d98d44b1db0eee8fd91e186b1243073b205404b0973752c571ecd"


def check(v):
    if not v:
        raise ValueError("Finite verification failed")


def generate(log):
    p, c, y = tables()
    raw = {}
    for n in SIZES:
        for goal, target in zip(GOALS, (c, y), strict=True):
            solver = Cover(p[:n], target[:n])
            size, path, fixed = solver.solve()
            key = f"{goal}_{n}"
            raw[key + "_size"] = size
            raw[key + "_sequence"] = path
            raw[key + "_fixed"] = fixed
        raw[f"read_{n}"] = revised(p[:n], y[:n], log)
    return raw


def meta():
    return {
        "registration": REG,
        "trace": LOG,
        "responses": TABLE,
        "goals": list(GOALS),
        "sizes": list(SIZES),
        "method": "adaptive",
        "originalLimit": 4,
    }


def collect(parent, out):
    log = source.load(parent, "choices", LOG)["trace"][:, 0, 4]
    out.mkdir()
    io.save(out / "finite.json", meta(), generate(log))


def follow(probes, labels, sequence):
    groups = {}
    complete = {}
    calls = []
    for i, path in enumerate(sequence):
        left = tuple(range(len(probes)))
        history = ()
        visited = set()
        for j in path:
            if j < 0:
                break
            check(0 <= j < probes.shape[1] and j not in visited)
            visited.add(j)
            check(groups.setdefault(history, j) == j)
            answer = probes[i, j]
            history += ((j, answer),)
            left = tuple(k for k in left if probes[k, j] == answer)
        check((path[len(visited) :] == -1).all())
        check(groups.setdefault(history, None) is None)
        check(all(np.array_equal(labels[k], labels[i]) for k in left))
        complete[history] = left
        calls.append(len(visited))
    return {
        "max": max(calls),
        "total": sum(calls),
        "histogram": np.bincount(calls).tolist(),
        "leaves": len(complete),
    }


def plans(raw, p, y, key):
    a, b = depths(p, y)
    row = raw[key + "_size"].tolist()
    path = raw[key + "_sequence"]
    fixed = raw[key + "_fixed"]
    if a is None:
        check(
            b is None
            and row == [-1, -1, -1]
            and (path == -1).all()
            and (fixed == -1).all()
        )
        return None
    stats = follow(p, y, path)
    check(row == [a, b, stats["total"]] and stats["max"] == a)
    check(follow(p, y, np.broadcast_to(fixed, path.shape))["max"] == b)
    return {
        "adaptive": a,
        "fixed": b,
        "fixedTests": fixed[:b].tolist(),
        "adaptiveCalls": stats,
    }


def comparison(pred, ref, truth):
    right = pred == truth
    answered = pred != -1
    wrong = answered & ~right
    previous_error = (ref != -1) & (ref != truth)
    return {
        "total": pred.size,
        "correct": int(right.sum()),
        "wrong": int(wrong.sum()),
        "held": int((~answered).sum()),
        "fullyRight": int(right.all(-1).sum()),
        "errorsToCorrect": int((previous_error & right).sum()),
        "errorsToHeld": int((previous_error & ~answered).sum()),
        "correctToHeld": int(((ref == truth) & ~answered).sum()),
    }


def audit(parent, folder, seal):
    path = folder / "finite.json"
    raw = io.load(path, seal)
    check(
        json.loads(path.read_text())
        == {**meta(), "raw": io.sha(path.with_suffix(".npz"))}
    )
    prior = source.load(parent, "choices", LOG)
    truth = source.load(parent, "outcomes", TABLE, LOG)
    log = prior["trace"][:, 0, 4]
    baseline = prior["bits"][:, 0, 4]
    new = generate(log)
    check(set(new) == set(raw))
    for k, v in new.items():
        check(
            v.dtype == raw[k].dtype
            and v.shape == raw[k].shape
            and v.tobytes() == raw[k].tobytes()
        )
    p, c, y = tables()
    check(np.array_equal(truth["tests"], p))
    check(np.array_equal(truth["pairs"][:, :, 0] ^ truth["pairs"][:, :, 1], y))
    check(np.array_equal(c @ (1 << np.arange(10)), source.FAULTS))
    check(np.array_equal(raw["read_11"], baseline))
    groups = (slice(0, 11), slice(11, 56), slice(56, 176))
    report = {}
    for n in SIZES:
        result = {
            k: plans(raw, p[:n], g[:n], f"{k}_{n}")
            for k, g in zip(GOALS, (c, y), strict=True)
        }
        pred = raw[f"read_{n}"]
        check(np.all((pred[:n] == -1) | (pred[:n] == y[:n])))
        for seq, votes in zip(log, pred, strict=True):
            eligible = [
                i
                for i in range(n)
                if all(k == -1 or truth["tests"][i, k] == x for k, x in seq)
            ]
            for j, bit in enumerate(votes):
                choices = {y[i, j] for i in eligible}
                check((choices == {bit}) if len(choices) == 1 else bit == -1)
        result["sameEvidence"] = [
            comparison(pred[idx], baseline[idx], y[idx]) for idx in groups
        ]
        report[n] = result
    cyclic = [
        source.TESTS.index(sum(1 << ((i + j) % 5) for j in range(3))) for i in range(5)
    ]
    cyclic_paths = np.broadcast_to(cyclic, (11, 5))
    check(follow(p[:11], c[:11], cyclic_paths)["leaves"] == 11)
    return {"registration": REG, "seal": seal, "cycle": cyclic, "results": report}


if __name__ == "__main__":
    parent, folder = map(Path, sys.argv[1:3])
    if len(sys.argv) == 3:
        collect(parent, folder)
    elif len(sys.argv) == 4:
        print(
            json.dumps(
                audit(parent, folder, sys.argv[3]), sort_keys=True, allow_nan=False
            )
        )
    else:
        raise SystemExit("PARENT DIR [ARCHIVE_SHA256]")
