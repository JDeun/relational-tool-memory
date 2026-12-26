"""R7190. Contrast each fixed late candidate with its matched controls."""

import numpy as np
import rtm_repair_latepair_policy as p

src, io, PINS = p.src, p.io, p.PINS
DEST = src.file(7190, "score")
LOCK = "a3a8bf79214e93bbcf03f75ede022669d7f79bc4067cf3aee42e9d532d8321cf"
COMMIT = "fde26f71ed304e9ecaac9bcabe82025090004bd1"
EPS = 1e-12
CANDIDATES = (0, 46)
GAPS = ("relation", "reversed", "cases", "old", "direct")


def contrasts(rows, transfer):
    def compare(mean, i):
        if transfer:
            bank = mean[:, 6]
            best = bank[:, p.DIRECT].max(-1)
            extras = [mean[..., p.DIRECT].max((1, 2))]
        else:
            bank = mean[:, 50:]
            best = mean[:, p.CLEAN].max(-1)
            extras = [mean[:, 0]]
        controls = [
            bank[:, j] for j in ((24, 44, 48, 23) if i == 0 else (45, 47, 48, 23))
        ]
        if i == 46:
            extras.insert(0, bank[:, 0])
        return bank[:, i, None] - np.stack([*controls, best, *extras], -1)

    result = {}
    for i in CANDIDATES:
        result[f"delta{i}"] = compare(rows.mean(0), i)
        result[f"leave{i}"] = np.stack(
            [compare(rows[np.arange(16) // 2 != g].mean(0), i) for g in range(8)]
        )
    return result


def gates(result, passed, transfer=False, safe=True):
    if passed.shape != (2,) or passed.dtype.kind != "b":
        raise ValueError("Need two restoration checks")
    hits = []
    for i in CANDIDATES:
        delta = result[f"delta{i}"]
        required = np.full_like(delta, 0.01, dtype=float)
        if not transfer:
            required[:, -1] = 0.03
        ok = (delta >= required - EPS) & (result[f"leave{i}"].min(0) > EPS)
        result[f"accepted{i}"] = ok & passed[:, None] & safe
        hits.append(result[f"accepted{i}"].all())
    result["both"] = np.array(hits)
    return result


def evaluate(choice, index, passed):
    if (
        choice.shape != (2, 118, 128)
        or index.shape != (128, 3)
        or not np.isin(choice, (-1, 0, 1)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid decisions or ticket allocation")
    slot = index[:, :2] @ np.array([2, 1])
    if not np.array_equal(np.sort(slot), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced groups")
    points = (1 + choice * (1 - 2 * index[:, 2])) / 2
    rows = np.stack([points[..., slot == k].mean(-1) for k in range(16)])
    return gates({"mean": rows.mean(0), **contrasts(rows, False)}, passed)


def report():
    if PINS[7189] != LOCK:
        raise ValueError("Choices changed")
    f = io.load(p.DEST, LOCK)
    index = io.load(src.DEST, PINS[7186])["index"]
    return {
        "run": 7190,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7186, 7189)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.METHODS,
        "gaps0": (*GAPS, "off"),
        "gaps46": (*GAPS, "originalFusion", "off"),
        "layout": "Clean proportions. Reselect the best direct control for each omitted tool. Candidate ids refer to the bank following the first 50 methods.",
    }, evaluate(f["choice"], index, f["passed"])


if __name__ == "__main__":
    io.save(DEST, *report())
