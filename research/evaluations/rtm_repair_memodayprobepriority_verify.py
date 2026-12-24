"""R9616. Verify the response-based ordering, replay all trust plans and score nine arms."""

import numpy as np
import rtm_repair_memodaymixgain_fit as mix
import rtm_repair_memodayselectgain_data as panel
from rtm_repair_memodayfocuspair_panel import _labels

eq = np.testing.assert_array_equal


def priority(prob, scores):
    eq(prob.shape, (2, 16, 16))
    eq(scores.shape, (2, 26, 3, 16, 16))
    if not ((0 <= prob) & (prob <= 1)).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid relevance or response")
    flips = (scores[:, 5, 0] > 0) != (scores[:, 5, 2] > 0)
    return np.where(flips, prob, 0).sum(-1)


def replay(old, probability):
    n = len(old)
    eq(old.shape, (n, 32))
    eq(probability.shape, (n, 2, 2, 4, 3, 32))
    if (
        not np.isin(old, (-1, 1)).all()
        or not ((probability >= 0) & (probability <= 1)).all()
    ):
        raise ValueError("Invalid prior or posterior")
    left = np.where(old[:, None, None, None, None] == 1, 1 - probability, probability)
    hard = np.select([left > 0.5, left == 0.5], [8, 4], 0)
    ticks = np.moveaxis(hard, -2, 0).astype(np.uint8)
    eq(ticks[..., :2, :], ticks[..., 2:, :])
    return ticks


def contexts(scores, ticks, old, truth, labels):
    n = len(old)
    eq(ticks.shape, (3, n, 2, 2, 4, 32))
    eq(truth.shape, (n, 2, 32))
    eq(labels.shape, (16, 16, 2))
    if not np.isin(truth, (-1, 1)).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("Invalid truth or label")
    stale = ticks[..., 1, :] // 4
    random = stale[0]
    prior = np.broadcast_to(1 + old[:, None, None], random.shape)
    side = (truth[:, None] < 0).astype(int)
    site = np.tile(np.arange(16), 2)
    out = np.empty((2, 2, 9, n, 16))
    for model in range(2):
        own = stale[1 + model]
        levels = (own, random, prior, *([own] * 5), random)
        for arm, reader in enumerate((0, 0, 0, 3, 4, 5, 6, 7, 3)):
            # The response depends on the phase only through the restored tick.
            correct = (scores[model, reader, ..., None] > 0) == labels
            hits = correct.sum(2)[levels[arm], site, side]
            out[model, :, arm] = (
                (hits[..., :16] + hits[..., 16:]).mean(2).transpose(1, 0, 2)
            )
    return out


def intervals(context):
    rng = np.random.default_rng(946101)

    def counts(size):
        draws = rng.integers(size, size=(4096, size))
        return np.stack([np.bincount(row, minlength=size) for row in draws]).astype(
            float
        )

    n = context.shape[-2]
    histories, scenarios = counts(n), counts(16)
    delta = context[:, :, :1] - context
    ci = np.empty((*delta.shape[:-2], 2))
    for idx in np.ndindex(ci.shape[:-1]):
        samples = ((histories @ delta[idx]) * scenarios).sum(-1) / n
        ci[idx] = np.percentile(samples, [2.5, 97.5])
    return ci


def cost(ns):
    eq(ns.shape, (len(ns), 2, 2, 4, 3, 2))
    if ns.dtype.kind not in "iu" or ns.min() <= 0:
        raise ValueError("Expected positive probe durations")
    stale = ns[:, :, :, 1].transpose(3, 1, 4, 0, 2)
    return np.percentile(stale, [50, 95], axis=(-2, -1))


def masks(gain, ci, restored):
    passes = (ci[:, 0, :, 0] > 0) & (gain[:, 1] >= -1)
    better = restored & passes[:, 1] & (gain[:, 0, 1] >= 1)
    direct = passes[:, 3:8] & (gain[:, 0, 3:8] >= 8)
    return better, better & direct.all(-1)


def report():
    import rtm_repair_memodayprobepriority_data as m
    from rtm_repair_memodayprobepriority_audit import audit

    policy = mix.read(9599)
    scores = policy["scores"]
    rank = priority(policy["prob"], scores)
    stored_rank = m.read(9612)["priority"]
    eq(stored_rank.shape, rank.shape)
    eq(stored_rank.dtype, np.float64)
    eq(stored_rank, rank)
    bank = m.read(9613)
    audit(bank, rank)
    eq(len(bank["old"]), 512)
    ticks = replay(bank["old"], bank["prob"])
    stored = m.read(9614)["ticks"]
    eq(stored.dtype, np.uint8)
    eq(stored, ticks)
    labels = _labels(panel.read(9586)["index"], 958601).reshape(16, 16, 2)
    context = contexts(scores, ticks, bank["old"], bank["truth"], labels)
    mean = context.mean(-2).sum(-1)
    gain = mean[:, :, :1] - mean
    ci = intervals(context)
    median, p95 = cost(bank["ns"])
    restored = np.asarray(np.array_equal(ticks[..., :2, :], ticks[..., 2:, :]))
    better, superior = masks(gain, ci, restored)
    saved = m.read(9615)
    for name, expected in (
        ("context", context),
        ("mean", mean),
        ("gain", gain),
        ("ci", ci),
        ("medianNs", median),
        ("p95Ns", p95),
        ("restored", restored),
        ("better", better),
        ("superior", superior),
    ):
        eq(saved[name].shape, expected.shape)
        eq(saved[name].dtype, expected.dtype)
        np.testing.assert_allclose(
            saved[name], expected, rtol=0, atol=1e-9, equal_nan=False
        )
    return {
        "run": 9616,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9329, 9586, 9599, 9612, 9613, 9614, 9615)],
        "layout": "Independent response priorities, audited DP replies, restored hard routes, nine-arm paired outcomes and stale phase probe times. Decisions by model.",
    }, {"reproduced": np.asarray(True), "better": better, "superior": superior}


if __name__ == "__main__":
    import rtm_repair_memodayprobepriority_data as m

    m.io.save(m.file(9616, "verify"), *report())
