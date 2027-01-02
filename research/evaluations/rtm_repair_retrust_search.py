"""R6686. Vary only the start distribution and reset rate on the same paid bits."""

from time import perf_counter

import numpy as np
import rtm_repair_drift_belief as previous

io = previous.io
PINS = previous.PINS
REG = "0a066f41d8b0f505fcb6c9d933f77e97cb79c9ee"
GRID = previous.GRID
PRIORS = ((1.0, 3.0), (1.0, 1.0), (0.5, 0.5), (0.5, 1.5))
CONFIG = tuple((a, b, d) for a, b in PRIORS for d in (96, 192, 48, 24))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-retrust-{label}.json"


DEST = file(6686, "search")


def check(sel, reply):
    if (
        sel.shape != reply.shape
        or not sel.ndim
        or not sel.size
        or sel.dtype.kind != "i"
        or reply.dtype.kind != "i"
        or not np.isin(sel, [-1, 0, 1]).all()
        or not np.isin(reply, [-1, 0, 1]).all()
        or not np.array_equal(sel < 0, reply < 0)
    ):
        raise ValueError("Invalid observation trace")


def forecast(sel, reply, config):
    check(sel, reply)
    if tuple(config) not in CONFIG:
        raise ValueError("Unknown prior")
    a, b, d = config
    start = GRID ** (a - 1) * (1 - GRID) ** (b - 1)
    start /= start.sum()
    state = np.broadcast_to(start, (*sel.shape[:-1], 2, len(GRID)))
    probabilities = np.empty((*sel.shape, 2))
    for t in range(sel.shape[-1]):
        state = state * (1 - 1 / d) + start / d
        probabilities[..., t, :] = state @ GRID
        observe = sel[..., t, None] == np.arange(2)
        likelihood = np.where(reply[..., t, None] == 1, GRID, 1 - GRID)
        state *= np.where(observe[..., None], likelihood[..., None, :], 1.0)
        state /= state.sum(-1, keepdims=True)
    return probabilities


def simple(sel, reply):
    check(sel, reply)
    shape = sel.shape
    sel = sel.reshape(-1, shape[-1])
    reply = reply.reshape(sel.shape)
    visits = np.zeros((len(sel), 2), int)
    count = np.zeros_like(visits)
    ring = np.zeros((*visits.shape, 16), np.int8)
    result = np.empty((2, *sel.shape, 2))
    for i in range(shape[-1]):
        result[0, :, i] = (1 + ring.sum(-1)) / (4 + visits.clip(max=16))
        result[1, :, i] = (1 + count) / (4 + visits)
        rows = np.flatnonzero(sel[:, i] >= 0)
        which = sel[rows, i]
        obs = reply[rows, i]
        ring[rows, which, visits[rows, which] % 16] = obs
        visits[rows, which] += 1
        count[rows, which] += obs
    return result.reshape(2, *shape, 2)


def paid_loss(sel, reply, p):
    check(sel, reply)
    if (
        p.shape != (*sel.shape, 2)
        or not np.isfinite(p).all()
        or p.min() <= 0
        or p.max() >= 1
    ):
        raise ValueError("Forecast out of range")
    q = np.take_along_axis(p, sel.clip(min=0)[..., None], axis=-1)[..., 0]
    prob = np.where(reply == 1, q, 1 - q)
    n = (sel >= 0).sum(-1)
    if (n == 0).any():
        raise ValueError("No observed reply")
    return -np.where(sel >= 0, np.log(prob), 0.0).sum(-1) / n


def report():
    path = io.ROOT / "rtm-autoresearch-6591-prefix-repair-replica-trust.json"
    z = io.load(path, PINS[6591])
    sel, reply = z["selected"], z["reply"]
    if sel.shape != (2, 7, 2, 16, 720) or not ((sel >= 0).sum(-1) == 360).all():
        raise ValueError("Acquisition budget mismatch")
    rows = []
    seconds = []
    for i, c in enumerate(CONFIG):
        tic = perf_counter()
        q = forecast(sel, reply, c)
        seconds.append(perf_counter() - tic)
        if not i:
            np.testing.assert_allclose(q, z["belief"], atol=1e-13, rtol=0)
        rows.append(paid_loss(sel, reply, q))
        print("done", i + 1, flush=True)
    reference = simple(sel, reply)
    np.testing.assert_array_equal(reference, np.stack([z["prior"], z["lifetime"]]))
    controls = np.stack([paid_loss(sel, reply, k) for k in reference])
    return {
        "run": 6686,
        "registration": REG,
        "sources": [PINS[6591]],
        "layout": "Configurations are beta shapes and reciprocal reset rates. Mean log loss per paid reply, by model, scenario, population and trajectory. Additional controls are a 16-response window and cumulative estimate. State size remains 20 per source.",
    }, {
        "config": np.asarray(CONFIG),
        "nll": np.stack(rows),
        "controls": controls,
        "seconds": np.array(seconds),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
