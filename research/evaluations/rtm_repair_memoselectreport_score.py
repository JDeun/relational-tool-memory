"""R8249. Integrate over audit histories and an independent target report."""

import numpy as np
import rtm_repair_memoselectreport_policy as p

io, PINS = p.io, p.PINS
LOCK = "12f397221a29265496a0774cf2675161284542c3ae5e8488d9b02daf0d27f529"
COMMIT = "e1038d36f7c229cdc4f389cf13324f5a2d58b078"
DEST = p.file(8249, "score")


def compare(rate):
    best = rate[..., 2:].max(axis=(-2, -1), keepdims=False)
    return rate[..., 0, 0, None] - np.concatenate(
        (rate[..., 1:, 0], best[..., None]), axis=-1
    )


def compute(weights, table, reply, target, keep, group):
    if (
        weights.shape != (2, 2, 128, 6, 3)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("Bad branch mass")
    np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-12, rtol=0)
    if (
        table.shape != (2, 128, 3, 8, 26)
        or table.dtype.kind != "b"
        or reply.shape != (2, 128)
        or not np.isin(reply, [0, 1]).all()
    ):
        raise ValueError("Unknown reader or observed bit")
    hit = ((table == target[None, :, None, :, None]) | ~keep[:, :, None, :, None]).all(
        3
    )
    ix = np.stack((np.zeros_like(reply), 1 + reply, 2 - reply), axis=-1).astype(int)
    by_correctness = np.take_along_axis(hit, ix[..., None], axis=2)
    success = np.einsum("emifb,mibr->emifr", weights, by_correctness)
    rate = success.mean(2)
    gap = compare(rate)
    grouped = success[:, :, group.argsort()].reshape(2, 2, 16, 8, 6, 26).mean(3)
    samples = np.random.default_rng(824804).integers(8, size=(4096, 2, 8))
    samples[:, 1] += 8
    mass = np.zeros((4096, 16))
    np.add.at(mass, (np.arange(4096)[:, None], samples.reshape(4096, -1)), 1 / 16)
    reps = (mass @ grouped.reshape(2, 2, 16, -1)).reshape(2, 2, 4096, 6, 26)
    ci = np.quantile(compare(reps), (0.025, 0.975), axis=2).transpose(1, 2, 3, 0)
    selective = ((gap[..., 1:5] >= 0.005) & (ci[..., 1:5, 0] > 0)).all(-1)
    return {
        "rate": rate,
        "delta": gap,
        "interval": ci,
        "selective": selective,
        "internal": selective & (gap[..., 5] >= 0.02) & (ci[..., 5, 0] > 0),
    }


def report():
    if PINS.get(8248) != LOCK:
        raise ValueError("Unfrozen confidence gate")
    h = io.load(p.DEST, LOCK)
    z = io.load(p.p.previous.file(8234, "score"), PINS[8234])
    return {
        "run": 8249,
        "registration": p.REG,
        "commit": COMMIT,
        "freeze": LOCK,
        "sources": [PINS[8234], LOCK],
        "layout": "Expected perfect wordings across four audits and one independent target report. Refit no parameters.",
    }, compute(h["weights"], h["table"], z["reply"], z["target"], z["keep"], z["group"])


if __name__ == "__main__":
    io.save(DEST, *report())
