"""R7680. Compare six pre-decision histories as source dependence changes."""

import numpy as np
import rtm_repair_memopartial_policy as prior

io, PINS = prior.io, prior.PINS
REG = "f80b56578a760506a46f31242be23cd0d260e077"
METHODS = ("cap 2", "unbounded", "last 16", "last informative", "coin", "known q")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoforget-{label}.json"


DEST = file(7680, "policy")


def same(hist):
    mid = len(hist) // 2
    return hist[mid] / 2 + hist[mid + 1 :].sum()


def rates(probs):
    cap = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    acc = np.ones(1)
    last = 0.5
    rate = np.empty((len(probs), 4))
    for i, step in enumerate(probs):
        recent = np.ones(1)
        for v in probs[max(i - 16, 0) : i]:
            recent = np.convolve(recent, v)
        rate[i] = same(cap), same(acc), same(recent), last
        acc = np.convolve(acc, step)
        last = step[2] + step[1] * last
        dist = np.convolve(cap, step)
        cap = dist[1:-1].copy()
        cap[0] += dist[0]
        cap[-1] += dist[-1]
    np.testing.assert_allclose((cap.sum(), acc.sum()), 1.0, atol=1e-12, rtol=0)
    return rate


def policy(update):
    if update.shape != (3, 3) or not (update >= 0).all():
        raise ValueError("Expected three ternary distributions")
    np.testing.assert_allclose(update.sum(1), 1.0, atol=1e-12, rtol=0)
    index = np.zeros((5, 128), int)
    index[1, 64:] = 2
    index[2, 64:96] = 2
    index[3].reshape(8, 16)[1::2] = 2
    index[4] = 1
    q = np.array([0.9, 0.5, 0.1])[index]
    follow = np.full((5, 128, 6), 0.5)
    for n, s in enumerate(index):
        follow[n, :, :4] = rates(update[s])
    follow[..., 5] = 1 - index / 2
    return {
        "update": update,
        "index": index,
        "q": q,
        "followRate": follow,
        "methods": np.array(METHODS),
    }


def report():
    prior_data = io.load(prior.DEST, PINS[7677])
    return {
        "run": 7680,
        "registration": REG,
        "sources": [PINS[7677]],
        "layout": "Schedule, zero-based pair before update, method. Last 16 includes zero increments. Only known q can use the current regime.",
    }, policy(prior_data["update"])


if __name__ == "__main__":
    io.save(DEST, *report())
