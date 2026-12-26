"""R901. Clairvoyant bound on withholding a verified record for a single interval."""

from itertools import combinations

import numpy as np
import rtm_pair_trust_error as error
import torch

trial, b = error.trial, error.b
INTERVALS = [(0, 0), *combinations(range(9), 2)]
MASKS = np.asarray([[a <= j < end for j in range(8)] for a, end in INTERVALS])


def bound(off, on, t, y):
    assert off.shape == on.shape == y.shape == (128, 8)
    assert t.shape == (128,) and t.sum() == 64
    base = (np.where(t[:, None], on, off) - y) ** 2
    gain = base - (off - y) ** 2
    sums = gain @ MASKS.T
    prefix = np.concatenate([np.zeros((128, 1)), gain.cumsum(-1)], axis=1)
    for i, (a, end) in enumerate(INTERVALS):
        np.testing.assert_allclose(prefix[:, end] - prefix[:, a], sums[:, i], rtol=0, atol=1e-12)
    ids = sums.argmax(-1)
    best = MASKS[ids]
    assert not best[~t].any()
    common = int(sums.sum(0).argmax())
    # Compare the same chosen start with permanent non-use from that point on.
    onward = np.maximum.accumulate(best, axis=-1)
    restored = onward & ~best
    optimal = float((gain * best).mean())
    skipped = float((gain * onward).mean())
    recovery = float((-gain * restored).mean())
    np.testing.assert_allclose(optimal, skipped + recovery, atol=1e-12, rtol=0)
    free = float(gain.clip(min=0).mean())
    shared = float(sums[:, common].sum() / y.size)
    assert free + 1e-12 >= optimal and optimal + 1e-12 >= shared >= 0
    assert recovery >= -1e-12
    return {
        "brierVerified": float(base.mean()),
        "brierDrop": float(((off - y) ** 2).mean()),
        "brierBest": float(base.mean() - optimal),
        "gainOneGap": optimal,
        "gainPermanentSameStart": skipped,
        "gainRestoring": recovery,
        "gainShared": shared,
        "sharedInterval": list(INTERVALS[common]),
        "gainPerRequest": free,
        "withheld": int(best.any(-1).sum()),
        "resumed": int(restored.any(-1).sum()),
        "intervals": [list(INTERVALS[i]) for i in ids],
    }


def run():
    x, t, y = error.data()
    _, off, on, _ = trial.choice.decode(x)
    results = {n: bound(off[i], on[i], t[i], y[i]) for i, n in enumerate(error.names)}
    return {
        "run": 901,
        "heldTargets": 3072,
        "newTargets": 0,
        "usesHeldLabels": True,
        "intervalConvention": "zero-based half-open, empty = [0, 0]",
        "panels": results,
        "roomForConditionalGap": min(p["gainOneGap"] for p in results.values()) >= 0.001
        and min(p["gainShared"] for p in results.values()) < 0.001,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(run())
