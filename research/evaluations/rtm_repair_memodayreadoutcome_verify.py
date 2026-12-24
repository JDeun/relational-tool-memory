"""R9581. Rebuild the choices and paired gains for both query schedules."""

import numpy as np
import rtm_repair_memodayboost_data as boost
import rtm_repair_memodaywriter_data as writer
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodayresolve_verify import reconstruct

eq = np.testing.assert_array_equal


def choices(bank):
    """Decode the ordered DP and eight-fresh transcripts separately."""

    def replay(arm):
        arrays = [bank[k][..., arm, :] for k in ("prob", "site", "copy", "reply")]
        for a in arrays:
            eq(a[..., :2, :], a[..., 2:, :])
        return reconstruct(bank["old"], *arrays)

    dp, group = replay(4)
    fresh, coverage = replay(0)
    eq((coverage > 0).sum(-1), 8)
    hard, rounded, old, _, last = dp
    unobserved = group == 0
    ticks = np.stack(
        [
            hard,
            rounded,
            old,
            fresh[0],
            last,
            np.where(unobserved, hard, rounded),
            np.where(unobserved, rounded, hard),
        ]
    )
    # A fixed score table implies identical decisions for restored ticks.
    eq(ticks[..., :2, :], ticks[..., 2:, :])
    return ticks


def contexts(scores, labels, truth, ticks):
    """Count decisions site by site in the stale phase, preserving both twins."""
    n = len(truth)
    eq(truth.shape, (n, 2, 32))
    eq(ticks.shape, (7, n, 2, 2, 4, 32))
    eq(labels.shape, (16, 16, 2))
    eq(scores.shape[0], 2)
    eq(scores.shape[2:], (9, 16, 16))
    if not np.isfinite(scores).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Invalid reader or history")
    context = np.zeros((2, 5, 2, 7, n, 16))
    for reader, arm in enumerate((0, 3, 4, 5, 6)):
        for model in range(2):
            matches = ((scores[model, arm, ..., None] > 0) == labels).sum(-2)
            for site in range(32):
                column = site % 16
                side = (truth[:, :, site] < 0).astype(int)
                for regime in range(2):
                    tick = ticks[:, :, regime, :, 1, site]
                    values = matches[tick, column, side]
                    context[model, reader, regime, :, :, column] += values.mean(-1)
    # The two hybrids partition the difference even before aggregation.
    eq(
        context[..., 0, :, :] + context[..., 1, :, :],
        context[..., 5, :, :] + context[..., 6, :, :],
    )
    return context


def bounds(ctx):
    """Recompute paired percentiles with explicit bootstrap multiplicities."""
    rng = np.random.default_rng(946101)
    n, groups = ctx.shape[-2:]

    def counts(size):
        draws = rng.integers(size, size=(4096, size))
        return np.stack([np.bincount(row, minlength=size) for row in draws]).astype(
            float
        )

    history, scenario = counts(n), counts(groups)
    out = np.zeros((*ctx.shape[:-2], 2))
    for arm in range(1, 7):
        contrast = ctx[..., 0, :, :] - ctx[..., arm, :, :]
        samples = ((history @ contrast) * scenario).sum(-1) / n
        out[..., arm, :] = np.moveaxis(
            np.percentile(samples, [2.5, 97.5], axis=-1), 0, -1
        )
    return out


def gates(gain, ci, restored, hooks):
    eq(hooks.shape, (2, 2))
    return (
        (gain[..., 0, :] >= 1)
        & (ci[..., 0, :, 0] > 0)
        & (gain[..., 1, :] >= -1)
        & hooks[:, :, None, None]
        & restored
    )


def report():
    import rtm_repair_memodayreadoutcome_policy as m

    ticks, s = m.read(9579)["ticks"], m.read(9580)
    eq(ticks.shape, (2, 7, 512, 2, 2, 4, 32))
    panels = []
    for i, (source, start, locked, key) in enumerate(
        ((writer, 9550, 9557, "scores"), (boost, 9570, 9574, "pred"))
    ):
        labels = _labels(source.read(start)["index"], start * 100 + 1).reshape(
            16, 16, 2
        )
        data = source.read(start + 1)
        actions = choices(data)
        eq(actions, ticks[i])
        panels.append(
            contexts(source.read(locked)[key], labels, data["truth"], actions)
        )
    ctx = np.stack(panels)
    eq(s["restored"], np.asarray(True))
    eq(s["context"], ctx)
    mean = ctx.mean(-2).sum(-1)
    gain = mean[..., :1] - mean
    eq(s["mean"], mean)
    eq(s["gain"], gain)
    eq(gain[..., 1], gain[..., 5] + gain[..., 6])
    ci = bounds(ctx)
    np.testing.assert_allclose(s["ci"], ci, rtol=0, atol=1e-10, equal_nan=False)
    hooks = np.stack((writer.read(9559)["hooks"], boost.read(9576)["hooks"]))
    passed = gates(gain, ci, s["restored"], hooks)
    eq(s["passed"], passed)
    return {
        "run": 9581,
        "registration": m.REG,
        "sources": [
            m.PINS[n]
            for n in (9550, 9551, 9557, 9559, 9570, 9571, 9574, 9576, 9579, 9580)
        ],
        "layout": "Both eight-read transcripts, restored ticks, seven site-wise rules, exact hybrid partition, paired intervals and hook-masked decisions by panel, model, reader and rule.",
    }, {"reproduced": np.asarray(True), "passed": passed}


if __name__ == "__main__":
    import rtm_repair_memodayreadoutcome_policy as m

    m.io.save(m.file(9581, "verify"), *report())
