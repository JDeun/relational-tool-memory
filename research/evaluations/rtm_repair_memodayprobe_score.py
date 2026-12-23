"""R8649. Reveal only the chosen queries and apply each result locally."""

import sqlite3

import numpy as np
import rtm_repair_memodayprobe_data as data
from rtm_repair_memodayboth_grade import SEED, grade
from rtm_repair_memodayprobe_service import observe


def update(raw, pairs, first, mask, service):
    offers, seen = service["candidates"], service["observed"]
    if not np.array_equal(mask, seen >= 0) or not np.all(
        (seen[mask] >= 0) & (seen[mask] < 8)
    ):
        raise ValueError("Results must be restricted to chosen actions")
    supplier = seen == offers[:, 1]
    if (mask & ~supplier & (seen != offers[:, 0])).any():
        raise ValueError("Unexpected response from probe")
    answer = np.empty((2, 3, 7, 512, 32), dtype=np.int64)
    for i, r in enumerate(raw):
        values = r["values"].argmax(-1)
        answer[i, :, 6] = first[i, :, 0]
        for j in range(6):
            new = pairs.T[supplier[i, :, j].astype(int)]
            if j < 4:
                new = values[np.arange(3)[:, None, None], np.arange(512)[:, None], new]
            base = first[i, :, 0 if j < 4 else 2]
            answer[i, :, j] = np.where(mask[i, :, j, :, None], new, base)
    return answer


def upper(raw, pairs, source, initial, target):
    # In each eight, choose the two repairs with largest achievable increase
    # across the 32 orders, holding action locations fixed across orders.
    dates = pairs.T[source]
    oracle = []
    for i, r in enumerate(raw):
        values = r["values"].argmax(-1)
        final = values[np.arange(3)[:, None, None], np.arange(512)[:, None], dates]
        before = (initial[i] == target).sum(2)
        benefit = (final == target).sum(2) - before
        added = np.sort(benefit.reshape(3, 64, 8), axis=2)[:, :, -2:].sum((1, 2))
        oracle.append((before.sum(1) + added) / (512 * 32))
    return np.stack(oracle)


def report():
    perm = data.prior.permutation()
    pairs = data.prior.read(8642)["test"]
    raw = [data.prior.read(n) for n in (8643, 8644)]
    first = data.prior.read(8645)["prediction"]
    mask = data.read(8648)["mask"]
    service = observe(mask, perm)
    pred = update(raw, pairs, first, mask, service)
    out = grade(pred[:, :, :, perm.argsort()], pairs)
    target = out["target"][perm]
    correct = pred == target
    source = (target[:, 0] == pairs[0, 1]).astype(int)
    oracle = upper(raw, pairs, source, first[:, :, 0], target)
    base = first[:, :, [0, 0, 0, 0, 2, 2]] == target
    out.update(service)
    out.update(
        prediction=pred,
        oracle=oracle,
        fixed=(correct[:, :, :6] & ~base).sum((3, 4)),
        broken=(~correct[:, :, :6] & base).sum((3, 4)),
        replaced=np.count_nonzero(mask[:, :, 0] & ~mask[:, :, 1], axis=-1),
    )
    low = out["interval"][..., 0]
    win = (out["delta"][:, 0] >= 0.02) & (low[:, 0] > 0) & (low[:, 1:] > -0.02).all(1)
    out.update(passed=win, better=win[:, :2].all(1), direct=win[:, 3:5].all(1))
    return {
        "run": 8649,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8641, 8642, 8643, 8644, 8645, 8648)],
        "seed": SEED,
        "sqlite": sqlite3.sqlite_version,
        "diagnosticSeed": 864802,
        "arms": data.ARMS,
        "layout": "Observed diagnostic days only for paid requests. Internal date outcomes replayed from frozen model states. Oracle is a post-hoc bound.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8649, "score"), *report())
