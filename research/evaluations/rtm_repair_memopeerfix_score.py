"""R8270. Integrate errors of the current report separately from memory inversion."""

import numpy as np
import rtm_repair_memopeerfix_policy as p
from rtm_repair_memoauditwhich_metrics import _lead

io, PINS = p.io, p.PINS
LOCK = "997a8f110ed23380b4fac32c4cf0471f7177f4b85fb9920fed843abb4dddd738"
COMMIT = "d931821eb8c753722a5cd8a23ee38b17d0177a26"
DEST = p.file(8270, "score")


def compute(current, reverse, reply, target, keep, group):
    if (
        current.shape != (2, 2, 128, 2, 8, 26)
        or reverse.shape != (2, 2, 128, 2, 3)
        or current.dtype.kind != "b"
        or reverse.dtype.kind != "b"
    ):
        raise ValueError("Incomplete conditional decisions")
    if (
        reply.shape != (2, 128)
        or not np.isin(reply, [0, 1]).all()
        or target.shape != (128, 8)
        or keep.shape != (2, 128, 8)
        or not (keep.sum(2) == 7).all()
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected the scheduled panel")
    # Both possible predictions are precomputed. Only the delivered bit can
    # influence a correction. Ground truth determines the evaluation mass.
    hit = (current == target[None, None, :, None, :, None]) | ~keep[
        None, :, :, None, :, None
    ]
    full = hit.all(4)
    wins = np.empty((2, 2, 128, 2, 3, 26), bool)
    m, i = np.indices((2, 128))
    for mistake in (0, 1):
        observed = reply ^ mistake
        for history in (0, 1):
            flip = reverse[history, m, i, observed]
            raw = full[history, m, i, observed]
            swapped = full[1 - history, m, i, observed]
            wins[history, :, :, mistake] = np.where(
                flip[..., None], swapped[:, :, None, :], raw[:, :, None, :]
            )
    counts = wins.sum(2)
    family = wins[:, :, group.argsort()].reshape(2, 2, 16, 8, 2, 3, 26).sum(3)
    clean, bad = 9 * family[:, :, :, 0] + family[:, :, :, 1]
    samples = np.random.default_rng(826904).integers(8, size=(4096, 2, 8))
    samples[:, 1] += 8
    frequencies = np.zeros((4096, 16), np.int64)
    np.add.at(frequencies, (np.arange(4096)[:, None], samples.reshape(4096, 16)), 1)
    rate, delta, interval = [], [], []
    for risk in (1, 5, 9):
        row = (10 - risk) * clean + risk * bad
        score = row.sum(1)
        draws = (frequencies @ row.reshape(2, 16, -1)).reshape(2, 4096, 3, 26)
        rate.append(score / 12800)
        delta.append(_lead(score) / 12800)
        interval.append(
            np.quantile(_lead(draws) / 12800, (0.025, 0.975), axis=1).transpose(1, 2, 0)
        )
    bounds = np.stack(interval)
    diff = np.stack(delta)
    passed = (diff >= [0.01, 0.01, 0.02]) & (bounds[..., 0] > 0)
    return {
        "counts": counts,
        "rate": np.stack(rate),
        "delta": diff,
        "interval": bounds,
        "useful": passed[..., :2].all(-1),
        "internal": passed.all(-1),
    }


def report():
    if PINS.get(8269) != LOCK:
        raise ValueError("Missing frozen repair decisions")
    h = io.load(p.DEST, LOCK)
    table = io.load(p.base.DEST, PINS[8266])
    z = io.load(p.base.p.file(8258, "score"), PINS[8258])
    return {
        "run": 8270,
        "registration": p.REG,
        "sources": [PINS[8258], PINS[8266], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Report wrong 10%, independently invert the top record with probability 10, 50 (primary) and 90%. Expected seven-state success.",
    }, compute(
        table["current"], h["reverse"], z["reply"], z["target"], z["keep"], z["group"]
    )


if __name__ == "__main__":
    io.save(DEST, *report())
