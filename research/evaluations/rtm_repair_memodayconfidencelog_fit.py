"""R9360. Calibrate trust using only the historical validation set."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayuniquereply_data as previous
from rtm_prefix_locks import PINS

REG = "bebfd2cc893e7876c83a59e586203bd7fc3e33eb"
NAMES = ["fit", "data", "measure", "score", "verify"]


def file(n, label):
    if n not in range(9360, 9365) or label != NAMES[n - 9360]:
        raise ValueError("Invalid memodayconfidencelog stage")
    return (
        io.ROOT
        / f"rtm-autoresearch-{n}-prefix-repair-memodayconfidencelog-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9360]), PINS[n])


def apply(totals, first, probe, last, group):
    """The evidence transform never gets error locations, conditions or outcomes."""
    if (
        first.shape != probe.shape
        or first.shape[:-1] != last.shape
        or probe.shape[-1] != 32
        or totals.shape != (len(first), 2, 32)
        or group.shape != (len(first), 32)
    ):
        raise ValueError("Unaligned observations")
    recent = totals[:, 1, None, None, :]
    old = np.where(totals[:, 0, None, None, :] >= recent, 1, -1)
    now = np.where(recent == 0, old, np.sign(recent))
    votes = (old != now) * now * probe

    def split(mask):
        left = (votes * mask).sum(-1, keepdims=True)
        right = votes.sum(-1, keepdims=True) - left
        return np.abs(left) + np.abs(right), np.where(mask, left > 0, right > 0)

    public, prefer = split(np.arange(32) < 16)
    learned, other = split(group[:, None, None])
    switch = np.where(learned > public, other, prefer)
    sign = np.where(probe != 0, probe, np.where(switch, now, old)).astype(np.int8)
    reads = (probe != 0).astype(np.int64)
    repeat = (first != 0) & (np.arange(32) == last[..., None])
    state = reads + repeat * (1 + (first != probe).astype(np.int64))
    errors = (np.abs(votes).sum(-1, keepdims=True) - np.maximum(learned, public)) // 2
    cell = np.ravel_multi_index(
        (state, old != now, sign == old, np.minimum(2, errors), np.abs(recent) >= 6),
        (4, 2, 2, 3, 2),
    )
    return sign, cell.astype(np.int8)


def report():
    bank, live = previous.read(9356), previous.read(9357)
    sign, cell = apply(
        bank["totals"],
        live["first"],
        live["probe"][:, :, :, 2],
        live["last"][:, :, :, 2],
        live["group"],
    )
    np.testing.assert_array_equal(sign, live["sign"][:, :, :, 2])
    good = sign == bank["truth"][:, :, None]
    n = np.bincount(cell.ravel(), minlength=96)
    success = np.bincount(cell[good], minlength=96)
    trust = np.maximum(0.5, (success + 1) / (n + 2))
    return {
        "run": 9360,
        "registration": REG,
        "sources": [PINS[k] for k in (9356, 9357)],
        "layout": "Observed state, disagreement, retaining old choice, minority count and recent margin. Counts are from the strict targeted policy only.",
    }, {
        "n": n,
        "success": success,
        "constant": np.asarray(good.mean()),
        "trust": trust,
        "level": np.rint(trust * 8).astype(np.int8),
    }


if __name__ == "__main__":
    io.save(file(9360, "fit"), *report())
