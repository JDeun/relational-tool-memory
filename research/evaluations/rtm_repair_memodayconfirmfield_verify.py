"""R9282. Replay confirmation thresholds, probe coverage and recovery effects."""

import numpy as np
import rtm_repair_memodayconfirmfield_measure as m
from rtm_repair_memodaydriftfield_verify import _sites, _world
from rtm_repair_memodayfieldshift_verify import _history
from rtm_repair_memodayfocuspair_panel import _direction
from rtm_repair_memodayreadcost_verify import _percentile

eq = np.testing.assert_array_equal


def _schema(raw):
    eq(m.ARMS, ("uncertain", "one", "two", "balanced", "clipped"))
    eq(m.prev.REGIMES, ("retained", "permanent", "transient", "independent"))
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
        ("prior", (*grid, 16), np.int8),
        ("calls", grid, np.int8),
        ("wall", grid, np.int64),
        ("cpu", grid, np.int64),
    ):
        if raw[key].shape != size or raw[key].dtype != dtype:
            raise ValueError(f"Invalid {key} records")
    eq(raw["calls"], 2)
    if (raw["wall"] <= 0).any() or (raw["cpu"] <= 0).any():
        raise ValueError("Missing probe or update durations")
    rng = np.random.default_rng(928004)
    eq(
        raw["sequence"].reshape(-1, 5),
        np.stack([rng.permutation(5) for _ in range(64 * 4 * 64)]),
    )


def _selection(history, ties, frequency):
    sites = _sites(history, ties, frequency)
    sites[:, 1] = sites[:, 2]
    visits = np.zeros(16, int)
    for t, order in enumerate(ties):
        # The three shared uncertain probes never count toward coverage
        # of the twelve confident sites. Break equal counts in public order.
        pool = [j for j in order if frequency[t, j] != 4]
        if len(pool) != 12:
            raise ValueError("Wrong number of confident contexts")
        chosen = min(pool, key=visits.__getitem__)
        sites[t, 3, 3] = chosen
        visits[chosen] += 1
    eq(np.sort(visits), [0] * 4 + [5] * 8 + [6] * 4)
    return sites


def _evidence(frequency, sites, replies):
    # Scatter only queried responses. A sentinel keeps every unobserved
    # update distinct from a real negative response.
    observed = np.full((4, 64, 5, 16), -1, np.int16)
    np.put_along_axis(observed, np.broadcast_to(sites, replies.shape), replies, axis=-1)
    p = frequency[None, :, None, :]
    step = np.where(
        (observed < 0) | (p == 4), 0, np.where((observed == 1) == (p > 4), -1, 1)
    )
    step[:, :, 0] = 0
    prior = np.zeros_like(observed)
    prior[:, 1:, :4] = np.cumsum(step[:, :-1, :4], axis=1)
    # Only the capped arm needs a recurrence. Clip after each observation,
    # not once at the end of an unrestricted cumulative sum.
    for t in range(1, 64):
        prior[:, t, 4] = np.clip(prior[:, t - 1, 4] + step[:, t - 1, 4], -1, 2)
    flip = prior >= np.array([1, 1, 2, 2, 2])[None, None, :, None]
    unqueried = np.where(flip, p < 4, p > 4)
    return prior, np.where(observed < 0, unqueried, observed)


def _trace(raw, i, offset=800):
    # The R9277 history offset was 400. This panel adds another 400.
    history = i + offset
    counts = _history(history, raw["train"][i])
    first, second = _world(history, counts, raw["change"][i])
    bits = raw["bits"][i]
    eq(bits[..., :16], np.broadcast_to(first[:, None, :], bits[..., :16].shape))
    frequency = counts[np.arange(16), first]
    sites = _selection(history, raw["ties"][i], frequency)
    eq(raw["sites"][i], np.broadcast_to(sites, raw["sites"][i].shape))
    replies = bits[..., 16:]
    eq(replies, np.take_along_axis(second[:, :, None, :], sites[None], axis=3))
    prior, decisions = _evidence(frequency, sites, replies)
    eq(raw["prior"][i], prior)
    eq(raw["decision"][i], decisions)
    return (decisions == second[:, :, None, :]).sum(3)


def _summary(raw, hits):
    quarters = hits.reshape(64, 4, 4, 16, 5).sum(3)
    maintained, permanent = quarters[:, :2].sum(2).transpose(1, 0, 2)
    final = quarters[:, 2, -1]
    # All effects use the same 64 steps as a denominator. Scale the
    # final quarter by four so the bootstrap can use integer totals.
    delta = np.column_stack(
        (
            permanent[:, 2] - permanent[:, 0],
            maintained[:, 2] - maintained[:, 0],
            maintained[:, 2] - maintained[:, 1],
            permanent[:, 2] - permanent[:, 1],
            4 * (final[:, 4] - final[:, 2]),
            permanent[:, 4] - permanent[:, 2],
            permanent[:, 3] - permanent[:, 2],
            maintained[:, 3] - maintained[:, 2],
        )
    )
    draw = np.random.default_rng(928101).integers(64, size=(4096, 64))
    freq = np.stack([np.bincount(row, minlength=64) for row in draw])
    ordered = np.sort(freq @ delta, axis=0) / 4096
    ci = np.column_stack([_percentile(ordered, q, 40) for q in (1, 39)])
    effect = delta.sum(0) / 4096
    adopt = (
        effect[0] >= 0.5
        and ci[0, 0] > 0
        and effect[1] >= -0.5
        and ci[2, 0] > 0
        and effect[3] >= -0.25
    )
    recover = effect[4] >= 0.25 and ci[4, 0] > 0 and effect[5] >= -0.25
    wall = raw["wall"].transpose(0, 2, 1, 3).reshape(4096, 4, 5)
    return {
        "hits": hits.sum((0, 2)) / 4096,
        "quarter": quarters.sum(0).transpose(0, 2, 1) / 1024,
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
            raise ValueError(f"Invalid {key} summary")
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
        "run": 9282,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9267, 9280, 9281)],
        "layout": "Checked source histories, probe coverage, replies and signed evidence before every decision. Reconstructed quarterly accuracy, timings, eight paired intervals and both criteria.",
    }, check(m.prev.base.focus.read(9267), m.read(9280), m.read(9281))


if __name__ == "__main__":
    m.io.save(m.file(9282, "verify"), *report())
