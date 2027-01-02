"""R8252. Evaluate report-conditioned actions and the shared posterior's modal rule."""

import numpy as np
import rtm_repair_memobranchrisk_policy as p

io, PINS = p.io, p.PINS
LOCK = "3d6c558ee6185d4d69f541308695820347e90013ebc878657d9bf0917bdb7f56"
COMMIT = "e1038d36f7c229cdc4f389cf13324f5a2d58b078"
DEST = p.file(8252, "score")


def differences(rate):
    other = np.stack(
        (
            rate[..., 27:33].max(-1),
            rate[..., 2:26].max(-1),
            rate[..., 26],
            rate[..., 33:].max(-1),
        ),
        axis=-1,
    )
    return rate[..., :1] - other


def compute(h, table, reply, target, keep, group, ref):
    if table.shape != (2, 128, 3, 8, 26) or h["route"].shape != (
        2,
        2,
        128,
        4,
        2,
        2,
        26,
    ):
        raise ValueError("Missing reader paths")
    if not np.array_equal(keep.sum(2), np.full((2, 128), 7)):
        raise ValueError("Expected seven predictions per reader")
    np.testing.assert_array_equal(
        target[None].repeat(2, 0)[~keep].reshape(2, 128), reply
    )
    hit = ((table == target[None, :, None, :, None]) | ~keep[:, :, None, :, None]).all(
        3
    )
    match = ((h["outcome"] == target[None, :, :, None]) | ~keep[..., None]).all(2)
    np.testing.assert_array_equal(match.sum(-1), np.ones((2, 128)))
    # An erroneous source flips the observed report. The route itself can
    # depend on that bit, even when the number of audit successes is fixed.
    samples = np.zeros((2, 2, 128, 27))
    mi, wi = np.indices((2, 128))
    for env, old, now, correct in np.ndindex(2, 4, 2, 2):
        report = reply.astype(int) ^ (1 - correct)
        use = h["route"][env, mi, wi, old, now, report]
        rule = h["mapRule"][env, mi, wi, old, now, report]
        routed = np.take_along_axis(hit, use[:, :, None, :], axis=2).squeeze(2)
        modal = match[mi, wi, rule]
        samples[env] += h["mass"][env, old, now, correct] * np.concatenate(
            (routed, modal[..., None]), axis=2
        )
    b = np.stack((np.zeros_like(reply), 1 + reply, 2 - reply), axis=-1).astype(int)
    original = np.einsum(
        "emifb,mibr->emifr", ref, np.take_along_axis(hit, b[..., None], axis=2)
    )
    all_rates = np.concatenate(
        (samples, original[..., 0], original[..., 2:].reshape(2, 2, 128, -1)), axis=-1
    )
    rate = all_rates.mean(2)
    gap = differences(rate)
    # Recompute all three competing maxima separately in each paired draw.
    base = all_rates[:, :, group.argsort()].reshape(2, 2, 16, 8, 177).mean(3)
    rng = np.random.default_rng(825104)
    ids = rng.integers(8, size=(4096, 2, 8))
    ids[:, 1] += 8
    weights = np.zeros((4096, 16))
    np.add.at(weights, (np.arange(4096)[:, None], ids.reshape(4096, 16)), 1 / 16)
    reps = differences(weights @ base)
    interval = np.quantile(reps, [0.025, 0.975], axis=2).transpose(1, 2, 3, 0)
    passed = (gap >= [0.005, 0.02, 0.02, 0.02]) & (interval[..., 0] > 0)
    return {
        "rate": rate,
        "delta": gap,
        "interval": interval,
        "useful": passed[..., 0],
        "internal": passed.all(2),
    }


def report():
    if PINS.get(8251) != LOCK:
        raise ValueError("Missing frozen report decisions")
    h = io.load(p.DEST, LOCK)
    ref = io.load(p.previous.DEST, PINS[8248])
    z = io.load(p.previous.p.previous.file(8234, "score"), PINS[8234])
    return {
        "run": 8252,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[8234], PINS[8248], LOCK],
        "layout": "Expected seven-state success. Columns 0..25 route each reader, 26 posterior mode, 27..32 six R8248 internal policies, 33..176 policy-major R8248 direct readers.",
    }, compute(
        h, ref["table"], z["reply"], z["target"], z["keep"], z["group"], ref["weights"]
    )


if __name__ == "__main__":
    io.save(DEST, *report())
