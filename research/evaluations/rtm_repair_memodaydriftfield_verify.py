"""R9279. Independently replay sequential field queries and changes in trust."""

import numpy as np
import rtm_repair_memodaydriftfield_measure as m
from rtm_repair_memodayfieldshift_verify import _history
from rtm_repair_memodayfocuspair_panel import _direction
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal


def _schema(raw):
    eq(m.ARMS, ("uncertain", "randomUpdate", "mixed", "mixedUpdate", "mixedHazard"))
    eq(m.REGIMES, ("retained", "permanent", "transient", "independent"))
    grid = (64, 4, 64, 5)
    for key, size, dtype in (
        ("past", (16,), np.uint8),
        ("train", (64, 16, 16, 2), np.uint8),
        ("change", (64, 4, 64, 16, 2), np.uint8),
        ("ties", (64, 64, 16), np.int8),
        ("sequence", grid, np.int8),
        ("sites", (*grid, 4), np.int8),
        ("bits", (*grid, 20), np.uint8),
        ("decision", (*grid, 16), np.uint8),
        ("prior", (*grid, 16), np.float64),
        ("calls", grid, np.int8),
        ("wall", grid, np.int64),
        ("cpu", grid, np.int64),
    ):
        if raw[key].shape != size or raw[key].dtype != dtype:
            raise ValueError(f"Bad {key} array")
    eq(raw["calls"], 2)
    for key in ("wall", "cpu"):
        if (raw[key] <= 0).any():
            raise ValueError(f"Missing {key} duration")
    rng = np.random.default_rng(927704)
    sequence = np.stack([rng.permutation(5) for _ in range(64 * 4 * 64)])
    eq(raw["sequence"].reshape(-1, 5), sequence)


def _world(i, counts, change):
    rng = np.random.default_rng(9275100 + i)
    first = rng.integers(2, size=(64, 16))
    draw = rng.integers(8, size=(64, 16))
    flipped = rng.permutation(16)[:4]
    p = counts[np.arange(16), first]
    altered = p.copy()
    altered[:, flipped] = 8 - p[:, flipped]
    normal = draw < p
    permanent = draw < altered
    transient = normal.copy()
    transient[16:48] = permanent[16:48]
    second = np.stack((normal, permanent, transient, draw < 4))
    eq(change[..., 0], np.broadcast_to(first, second.shape))
    eq(change[..., 1], second)
    return first, second


def _sites(i, ties, frequency):
    rng = np.random.default_rng(9275200 + i)
    eq(ties, np.stack([rng.permutation(16) for _ in range(64)]))
    # Compute public priorities solely from training and first-field
    # observation. The three mixed arms must see identical evidence.
    risk = np.minimum(frequency, 8 - frequency)
    sites = np.empty((64, 5, 4), int)
    for t, row in enumerate(ties):
        order = row.tolist()
        top = sorted(order, key=risk[t].__getitem__, reverse=True)
        remaining = [site for site in order if site not in top[:3]]
        extra = min(remaining, key=risk[t].__getitem__)
        sites[t, 0] = top[:4]
        sites[t, 1] = order[:4]
        sites[t, 2:] = top[:3] + [extra]
    return sites


def _replay(probability, sites, replies):
    # Track all four regimes independently. The only live input for
    # updating q is the four replies obtained after the prediction.
    q = np.zeros((4, 5, 16))
    q[:, [1, 3, 4]] = 0.25
    priors = np.empty((4, 64, 5, 16))
    decisions = np.empty_like(priors, dtype=bool)
    for t, p in enumerate(probability):
        priors[:, t] = q
        pred = (1 - q) * p + q * (1 - p) > 0.5
        observed = replies[:, t]
        index = np.broadcast_to(sites[t], observed.shape)
        np.put_along_axis(pred, index, observed, axis=2)
        decisions[:, t] = pred
        # q=0 is absorbing in the two fixed policies. For the other
        # policies use the likelihoods of the very same observed bit.
        old = np.take_along_axis(q, index, axis=2)
        previous = p[sites[t]]
        likelihood = np.where(observed, previous, 1 - previous)
        numerator = old * (1 - likelihood)
        updated = numerator / ((1 - old) * likelihood + numerator)
        np.put_along_axis(q, index, updated, axis=2)
        q[:, 4] = 0.02 + 0.96 * q[:, 4]
    return priors, decisions


def _trace(raw, i):
    history = i + 400
    counts = _history(history, raw["train"][i])
    first, second = _world(history, counts, raw["change"][i])
    bits = raw["bits"][i]
    eq(bits[..., :16], np.broadcast_to(first[:, None, :], bits[..., :16].shape))
    frequency = counts[np.arange(16), first]
    sites = _sites(history, raw["ties"][i], frequency)
    eq(raw["sites"][i], np.broadcast_to(sites, raw["sites"][i].shape))
    replies = bits[..., 16:]
    eq(replies, np.take_along_axis(second[:, :, None, :], sites[None], axis=3))
    priors, decisions = _replay(frequency / 8, sites, replies)
    eq(raw["prior"][i], priors)
    eq(raw["decision"][i], decisions)
    return (decisions == second[:, :, None, :]).sum(3)


def _summary(raw, hits):
    totals = hits.sum(2)
    quarters = hits.reshape(64, 4, 4, 16, 5).sum(3)
    final = quarters[:, 2, -1]
    # Express every effect in units of 1/64 before resampling histories.
    delta = np.column_stack(
        (
            totals[:, 1, 3] - totals[:, 1, 0],
            totals[:, 0, 3] - totals[:, 0, 0],
            4 * (final[:, 4] - final[:, 3]),
            totals[:, 1, 4] - totals[:, 1, 3],
            totals[:, 1, 3] - totals[:, 1, 2],
            totals[:, 3, 3] - totals[:, 3, 0],
        )
    )
    draws = np.random.default_rng(927801).integers(64, size=(4096, 64))
    freq = np.stack([np.bincount(row, minlength=64) for row in draws])
    ordered = np.sort(freq @ delta, axis=0) / (64 * 64)
    ci = np.column_stack([_percentile(ordered, q, 40) for q in (1, 39)])
    effect = delta.sum(0) / (64 * 64)
    adopt = effect[0] >= 0.5 and ci[0, 0] > 0 and effect[1] >= -0.5
    recover = effect[2] >= 0.25 and ci[2, 0] > 0 and effect[3] >= -0.25
    wall = raw["wall"].transpose(0, 2, 1, 3).reshape(4096, 4, 5)
    return {
        "hits": totals.sum(0) / (64 * 64),
        "quarter": quarters.sum(0).transpose(0, 2, 1) / (64 * 16),
        "wallUs": wall.sum(0) / (4096 * 1000),
        "cpuUs": raw["cpu"].sum((0, 2)) / (4096 * 1000),
        "p95Us": _percentile(np.sort(wall, axis=0), 19, 20) / 1000,
        "effect": effect,
        "ci": ci,
        "adopt": np.asarray(adopt),
        "recover": np.asarray(recover),
    }


def check(bank, raw, score):
    _schema(raw)
    eq(raw["past"], _direction(bank)[0, 0, ::4] > 0)
    hits = np.stack([_trace(raw, i) for i in range(64)])
    expected = _summary(raw, hits)
    for key, value in expected.items():
        if score[key].shape != value.shape or score[key].dtype != value.dtype:
            raise ValueError(f"Unexpected {key} summary")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], value, rtol=1e-12, atol=1e-10, equal_nan=False, err_msg=key
            )
        else:
            eq(score[key], value, err_msg=key)
    return {
        "reproduced": np.asarray(True),
        **{k: expected[k] for k in ("effect", "ci", "adopt", "recover")},
    }


def report():
    return {
        "run": 9279,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9267, 9277, 9278)],
        "layout": "Replayed new histories, common draws, ordered live probes and pre-observation Bayesian states. Rechecked all decisions, quarterly outcomes, clocks and paired history intervals.",
    }, check(m.base.focus.read(9267), m.read(9277), m.read(9278))


if __name__ == "__main__":
    m.io.save(m.file(9279, "verify"), *report())
