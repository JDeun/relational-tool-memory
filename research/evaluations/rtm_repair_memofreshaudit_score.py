"""R8228. Exact expected all-seven accuracy when the reporting source may change."""

import numpy as np
import rtm_repair_memofreshaudit_policy as p

LOCK = "39674b0f1d7f7185ad5f247119f86d09f86a7bacaeb490b2a801898406423229"
COMMIT = "f675ca17967dc9562aecdc79f4a4f4a69a605546"
io, PINS = p.io, p.PINS
DEST = p.file(8228, "score")


def contrast(r):
    best = r[..., 2:].max(axis=(-2, -1))
    comp = np.stack(
        [r[..., 1, 0], r[..., 2, 0], r[..., 4, 0], r[..., 5, 0], r[..., 0, 1], best], -1
    )
    return r[..., 0, 0, None] - comp


def compute(weights, table, reply, target, keep, group):
    if (
        weights.shape != (2, 6, 3)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("Bad probability measure")
    np.testing.assert_allclose(weights.sum(-1), 1, rtol=0, atol=1e-12)
    if (
        table.shape != (2, 128, 3, 8, 26)
        or table.dtype.kind != "b"
        or not np.isin(reply, (0, 1)).all()
        or reply.shape != (2, 128)
        or keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(-1) == 7).all()
        or target.shape != (128, 8)
        or not np.isin(target, (0, 1)).all()
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Invalid action table, masks, groups or answers")
    order = np.stack([np.zeros_like(reply), 1 + reply, 2 - reply], -1).astype(int)
    correct = (
        (table == target[None, :, None, :, None]) | ~keep[:, :, None, :, None]
    ).all(3)
    ordered = np.take_along_axis(correct, order[..., None], axis=2)
    rates = np.einsum("efb,mnbr->emfnr", weights, ordered)
    rate = rates.mean(axis=3)
    delta = contrast(rate)
    grouped = rates[:, :, :, group.argsort()].reshape(2, 2, 6, 16, 8, 26).mean(axis=4)
    draws = np.random.default_rng(822704).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    counts = np.zeros((4096, 16))
    np.add.at(counts, (np.arange(4096)[:, None], draws.reshape(4096, -1)), 1 / 16)
    means = (counts @ grouped).swapaxes(2, 3)
    ci = np.quantile(contrast(means), (0.025, 0.975), axis=2).transpose(1, 2, 3, 0)
    passed = (delta >= [0.01, 0.01, 0.01, 0.01, 0.02, 0.02]) & (ci[..., 0] > 0)
    return {
        "rate": rate,
        "delta": delta,
        "interval": ci,
        "timely": passed[..., :4].all(-1),
        "internal": passed.all(-1),
    }


def report():
    if PINS.get(8227) != LOCK:
        raise ValueError("Unfrozen audit weights")
    h = io.load(p.DEST, LOCK)
    z = io.load(p.source.p.file(8219, "score"), PINS[8219])
    return {
        "run": 8228,
        "commit": COMMIT,
        "freeze": LOCK,
        "sources": [LOCK, PINS[8219]],
        "registration": p.REG,
        "layout": "Expected exact accuracy under two source transitions, paired by language family. Re-select best direct reader and audit policy jointly.",
    }, compute(h["weights"], h["table"], z["reply"], z["target"], z["keep"], z["group"])


if __name__ == "__main__":
    io.save(DEST, *report())
