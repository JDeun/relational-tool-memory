"""R9022. Score fading and recovery of confidence in prior tool records."""

import numpy as np
import rtm_repair_memodaytrail_data as data

SEED = 901908


def _validate(lock, source):
    shape = (128, 36, 64)
    prob, asked = lock["prob"], lock["asked"]
    if (
        source.shape != shape
        or source.dtype.kind not in "iu"
        or not np.isin(source, (0, 1)).all()
    ):
        raise ValueError("Expected binary sources for 128 complete streams")
    if (
        prob.shape != (128, 36, 5, 64)
        or prob.dtype != np.float64
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (prob > 1).any()
    ):
        raise ValueError("Expected valid float64 probabilities for all five paths")
    if (
        asked.shape != shape
        or asked.dtype != np.bool_
        or not (asked.sum(-1) == 24).all()
    ):
        raise ValueError("Expected 24 checks in each stream on each day")
    return prob, asked


def summarize(lock, source):
    prob, asked = _validate(lock, source)
    target = source[:, :, None, :]
    hits = ((prob > 0.5 + 1e-12) == target).sum(-1)
    loss = np.square(prob - target).mean(-1)
    phase_loss = loss.reshape(4, 32, 3, 12, 5)
    unasked = (np.abs(prob - 0.5) * ~asked[:, :, None, :]).sum(-1) / 40
    confidence = unasked.reshape(4, 32, 3, 12, 5)[:, :, :, -3:].mean((1, 3))
    start, weak, end = confidence[0, :, 0]

    # The final 32 streams never change regime and are reported separately.
    paired = (loss[:96] - loss[:96, :, :1]).mean(1)
    gain = paired.mean(0)
    draws = np.random.default_rng(SEED).integers(96, size=(4096, 96))
    ci = np.quantile(paired[draws].mean(1), (0.025, 0.975), axis=0).T
    wins = (gain >= 0.0005) & (ci[:, 0] > 0)
    passed = wins[1:3].all()
    return {
        "brier": loss.reshape(4, 32, 36, 5).mean((1, 2)),
        "hits": hits.reshape(4, 32, 36, 5).mean((1, 2)),
        "phases": phase_loss.mean((1, 3)),
        "first": phase_loss[:, :, :, :3].mean((1, 3)),
        "last": phase_loss[:, :, :, -3:].mean((1, 3)),
        "confidence": confidence,
        "gain": gain,
        "ci": ci,
        "passed": passed,
        "strong": passed & wins[3:].all(),
        "recovery": (weak < start) & (weak < end),
    }


def report():
    seeds = data.read(9019)["seeds"]
    lock = data.read(9021)
    return {
        "run": 9022,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9019, 9021)],
        "seed": SEED,
        "arms": data.ARMS,
        "layout": (
            "Reliability paths 90-50-90, 90-70-90, 50-90-50 and 90-90-90. "
            "Hits per day out of 64. Brier loss per 12-day phase and its first "
            "and last three days. Confidence uses the 40 unqueried policies on "
            "the last three days of each phase. Gains subtract adaptive loss "
            "from each path across the 96 changing streams."
        ),
    }, summarize(lock, data.labels(seeds))


if __name__ == "__main__":
    data.io.save(data.file(9022, "score"), *report())
