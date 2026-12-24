"""R9576. Independent SQL, amplified write, trust choice and paired decision audit."""

import numpy as np
import rtm_repair_memodayscalelog_data as history
import rtm_repair_memodaytailpair_data as pair
import rtm_repair_memodaywriter_data as writer
from rtm_repair_memodayboost_audit import check
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayresolve_verify import reconstruct
from rtm_repair_memodaytwincache_audit import audit
from rtm_repair_memodaytwincache_data import generate
from rtm_repair_memodaywriter_verify import controls

eq = np.testing.assert_array_equal


def replay(bank):
    for k, expected in generate(history.read(9329)["route"], 957101).items():
        eq(bank[k], expected)
    sign = (bank["keys"] == bank["route"][:, 1, None]) == bank["actions"]
    eq(bank["old"], np.where(sign.sum((1, 3)) >= 32, 1, -1))
    rng = np.random.default_rng(945401)
    eq(
        bank["schedule"].reshape(-1, 5),
        np.stack([rng.permutation(5) for _ in range(512 * 16)]),
    )
    if min(bank["ns"].min(), bank["build"], bank["pages"].min()) <= 0:
        raise ValueError("Invalid SQL timing or storage")
    audit(bank, bank)
    dp = [bank[k][..., 4, :] for k in ("prob", "site", "copy", "reply")]
    ticks, groups = reconstruct(bank["old"], *dp)
    for values in (*dp, ticks, groups):
        eq(values[..., :2, :], values[..., 2:, :])
    return ticks


def amplified(raw):
    high = raw["highError"]
    eq(high.shape, (16, 3, 2))
    if not np.isfinite(high).all() or high.min() < 0:
        raise ValueError("Invalid high-amplitude diagnostics")
    return bool(
        high.max() <= 0.001
        and not raw["delta"][1].any()
        and np.array_equal(raw["high"][0, 1], raw["z"].mean(0))
    )


def contexts(pred, boost, ticks, truth, labels):
    """Read both source bits and accumulate stale outcomes by twin and address."""
    n = len(truth)
    eq(truth.shape, (n, 2, 32))
    eq(labels.shape, (16, 16, 2))
    eq(pred.shape, (2, 8, 9, 16, 16))
    eq(boost.shape, (2, 8, 3, 16, 16))
    eq(ticks.shape, (5, n, 2, 2, 4, 32))
    if (
        not np.isin(truth, (-1, 1)).all()
        or not np.isin(ticks[0], (0, 4, 8)).all()
        or not np.isin(ticks, np.arange(9)).all()
        or not np.isfinite(pred).all()
        or not np.isfinite(boost).all()
    ):
        raise ValueError("Unexpected decision inputs")
    # Fixed scores by tick imply identical answers in both restored phase pairs.
    eq(ticks[..., :2, :], ticks[..., 2:, :])
    hard, rounded, prior, neutral, last = ticks[..., 1, :].astype(np.intp)
    high = hard // 4
    levels = {0: high, 8: 2 - high, 2: neutral, 9: prior, 18: last}
    for j in (3, 4, 5, 6, 7, 16):
        levels[j] = high
    for j in (1, 11, 12, 13, 14, 15, 17):
        levels[j] = hard
    for j in (10, 19, 20, 21, 22, 23, 24):
        levels[j] = rounded
    out = np.empty((2, 2, 25, n, 16))
    totals = np.empty((2, 2, 25, 2), dtype=np.int64)
    agreement = labels[..., 0] == labels[..., 1]
    site = np.arange(32) % 16
    side = (truth[:, None] < 0).astype(np.intp)
    for j in range(25):
        level = levels[j]
        path = boost if j in (0, 3, 4, 5, 6, 7, 8, 16) else pred
        reader = 0
        if j in (16, 17, 24):
            reader = 1
        elif j == 2:
            reader = 2
        elif 3 <= j % 8 <= 7:
            reader = j % 8
        for model in range(2):
            right = (path[model, reader, ..., None] > 0) == labels
            table = right.sum(2)
            by_site = table[level, site, side]
            by_context = by_site[..., :16] + by_site[..., 16:]
            out[model, :, j] = by_context.mean(2).transpose(1, 0, 2)
            same = (right[..., 0] & agreement).sum(-1)[level, site]
            totals[model, :, j, 0] = same.sum((0, 2, 3))
            totals[model, :, j, 1] = (by_site - same).sum((0, 2, 3))
    return out, totals


def intervals(context):
    """Two frequency matrices, shared resamples for the 25 arms and hard contrast."""
    n = context.shape[-2]
    rng = np.random.default_rng(946101)

    def draw(size):
        return np.stack(
            [
                np.bincount(x, minlength=size)
                for x in rng.integers(size, size=(4096, size))
            ]
        ).astype(float)

    histories, scenarios = draw(n), draw(16)
    delta = context[:, :, :1] - context
    hard = context[:, :, 1] - context[:, :, 10]

    def bounds(difference):
        totals = ((histories @ difference) * scenarios).sum(-1) / n
        return np.percentile(totals, [2.5, 97.5])

    ci = np.empty((*delta.shape[:-2], 2))
    for idx in np.ndindex(ci.shape[:-1]):
        ci[idx] = bounds(delta[idx])
    hard_ci = np.stack([bounds(hard[idx]) for idx in np.ndindex(2, 2)]).reshape(2, 2, 2)
    return ci, hard_ci


def masks(gain, ci, hard_gain, hard_ci, restored):
    replicate = (
        (hard_gain[:, 0] >= 1) & (hard_ci[:, 0, 0] > 0) & (hard_gain[:, 1] >= -1)
    )
    win = (gain[:, 0] >= 8) & (ci[:, 0, :, 0] > 0) & (gain[:, 1] >= -1)
    return {
        "replicated": replicate & restored,
        "improved": win[:, [1, 2, 16]].all(-1) & restored,
        "superior": win[:, 1:].all(-1) & restored,
    }


def report():
    import rtm_repair_memodayboost_data as m

    panel, bank, policy, s = map(m.read, (9570, 9571, 9574, 9575))
    facts = _labels(panel["index"], 957001).reshape(16, 16, 2)
    ticks = replay(bank)
    eq(ticks, policy["ticks"])
    reader = pair.read(9486)
    errors = []
    valid = []
    for i, width in enumerate((1024, 1536)):
        raw = m.read(9572 + i)
        eq(raw["x"].shape[-1], width)
        eq(raw["pred"], policy["pred"][i])
        eq(raw["boost"], policy["boost"][i])
        errors.append(check(raw, writer.read(9553 + i), heads(reader, i)))
        valid.append(controls(raw) and amplified(raw))
    hooks = np.asarray(valid)
    context, groups = contexts(
        policy["pred"], policy["boost"], ticks, bank["truth"], facts
    )
    mean = context.mean(-2).sum(-1)
    gain = mean[:, :, :1] - mean
    hard_gain = mean[:, :, 1] - mean[:, :, 10]
    ci, hard_ci = intervals(context)
    eq(s["restored"], np.asarray(True))
    eq(s["context"], context)
    eq(s["groupSum"], groups)
    eq(s["mean"], mean)
    eq(s["gain"], gain)
    eq(s["hardGain"], hard_gain)
    np.testing.assert_allclose(s["ci"], ci, atol=1e-10, rtol=0)
    np.testing.assert_allclose(s["hardCI"], hard_ci, atol=1e-10, rtol=0)
    gates = masks(gain, ci, hard_gain, hard_ci, s["restored"])
    for k, v in gates.items():
        eq(s[k], v)
    return {
        "run": 9576,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9329, 9486, 9553, 9554, *range(9570, 9576))],
        "layout": "Reconstructed DP trust choices, hook diagnostics, both score surfaces, 25 response paths, paired intervals and adoption gates. Errors by model, ordinary or amplified, and reader.",
    }, {
        "reproduced": np.asarray(True),
        "scoreError": np.stack(errors),
        "hooks": hooks,
        **{k: hooks & v for k, v in gates.items()},
    }


if __name__ == "__main__":
    import rtm_repair_memodayboost_data as m

    m.io.save(m.file(9576, "verify"), *report())
