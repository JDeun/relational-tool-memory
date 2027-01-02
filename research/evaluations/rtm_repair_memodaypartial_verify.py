"""R9655. Replay all SQL answers, six rules and both live hooks independently."""

import numpy as np
import rtm_repair_memodaymixgain_fit as mix
import rtm_repair_memodaypartial_data as m
from rtm_repair_memodaycausesplit_audit import check as split
from rtm_repair_memodaycausesplit_decisions import accuracy, paths
from rtm_repair_memodaycausesplit_verify import controls as partial
from rtm_repair_memodaycausewrite_audit import check
from rtm_repair_memodaycausewrite_decisions import paths as full
from rtm_repair_memodaycausewrite_legacy import check as legacy
from rtm_repair_memodaycausewrite_verify import controls
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaypartial_counts import contexts
from rtm_repair_memodaypartial_exact import replay as integer
from rtm_repair_memodaypartial_replay import replay
from rtm_repair_memodayprobepriority_verify import intervals

eq = np.testing.assert_array_equal


def routes(bank, policy, seal):
    hard, cause, prior, diverse, groups = replay(bank)
    p, regime = integer(groups)
    eq(p, policy["p"])
    eq(regime, policy["regime"])
    eq(diverse[..., 0], policy["diverse"])
    pooled = 6 + hard
    past = 6 + prior
    usual = cause * 3 + hard
    main = np.where(diverse, usual, pooled)
    source = np.select([p < 0.5, p > 0.5], [prior, 2 - prior], 1)
    indices = np.stack(
        (
            main,
            np.where(diverse, usual, past),
            usual,
            past,
            pooled,
            main // 3 * 3 + source,
        )
    )
    eq(indices, policy["indices"], strict=True)
    eq(indices, seal["indices"], strict=True)
    eq(indices[..., :2, :], indices[..., 2:, :])
    eq(indices[1, :, 2], indices[3, :, 2])
    eq(indices[0, :, 2], indices[4, :, 2])
    return indices


def physical(raw, panel, i, scores):
    base = m.prev.previous
    head = heads(base.pair.read(9486), i)
    params = m.prev.read(9620 + i)
    secondary = {k: raw[k] for k in ("x", "z", "prob", "unbound")}
    secondary.update({k[6:]: v for k, v in raw.items() if k.startswith("split_")})
    eq(paths(full(raw), secondary["common"], raw["prob"]), scores)
    err = check(raw, params, head)
    old = legacy(
        raw,
        panel,
        head,
        heads(base.read(9590), i),
        mix.read(9598),
        base.writer.read(9553 + i),
        i,
    )
    shared, live = split(secondary, raw, params, head, scores)
    return {
        "hooks": controls(raw) and partial(secondary),
        "scoreError": err,
        "legacyError": old,
        "commonError": shared,
        "physicalError": live,
        "prob": raw["prob"],
    }


def calibrate(bank, policy, data):
    flip = bank["old"][:, None, :] != bank["truth"]
    for c in range(3):
        left = bank["prob"][:, c, :, 1, 4]
        right = policy["p"][:, c, :, 1]
        eq(data["split"][c], policy["diverse"][:, c, :, 1].mean())
        eq(
            data["changed"][c],
            np.count_nonzero(np.sign(left - 0.5) != np.sign(right - 0.5))
            / (2 * len(flip)),
        )
        for j, p in enumerate((left, right)):
            error = np.abs(p - flip)
            np.testing.assert_allclose(
                data["brier"][c, j],
                np.sum(error**2) / (2 * len(flip)),
                rtol=0,
                atol=1e-12,
            )
            eq(
                data["sourceHits"][c, j],
                (np.count_nonzero(error < 0.5) + 0.5 * np.count_nonzero(error == 0.5))
                / (2 * len(flip)),
            )


def report():
    panel, bank, policy, seal, s = map(m.read, (9648, 9649, 9650, 9653, 9654))
    indices = routes(bank, policy, seal)
    labels = _labels(panel["index"], 964801).reshape(16, 16, 2)
    calibrate(bank, policy, s)
    diag = [physical(m.read(9651 + i), panel, i, seal["scores"][i]) for i in range(2)]
    result = {k: np.stack([v[k] for v in diag]) for k in diag[0]}
    result["accuracy"] = accuracy(result.pop("prob"), labels)
    context = contexts(seal["scores"], indices, bank["truth"], labels)
    eq(context, s["context"])
    mean = context.mean(-2).sum(-1)
    eq(mean, s["mean"])
    eq(mean, s["groups"].sum(-1))
    eq(s["restored"], True)
    gain = mean[:, :, :1] - mean
    eq(gain, s["gain"])
    ci = intervals(context)
    np.testing.assert_allclose(ci, s["ci"], rtol=0, atol=1e-10, equal_nan=False)
    wins = (
        (gain[:, 0] >= 8)
        & (ci[:, 0, :, 0] > 0)
        & (gain[:, 1] >= -1)
        & (gain[:, 2] >= -1)
    )
    decisions = {
        "better": (gain[:, 1, 24] >= 1)
        & (ci[:, 1, 24, 0] > 0)
        & (gain[:, 0, 24] >= -1)
        & (gain[:, 2, 24] >= -1),
        "direct": wins[:, [3, 4, 5, 6, 7]].all(1),
        "internal": wins[:, 2:8].all(1) & wins[:, 14],
        "superior": wins[:, 1:].all(1),
    }
    for k, v in decisions.items():
        eq(s[k], v)
        result[k] = v & result["hooks"]
    return m.meta(
        9655,
        [9329, 9486, 9553, 9554, 9590, 9598, 9620, 9621, *range(9648, 9655)],
        "Independent per-site replay, integer mixture, all reader grids and hook controls. Paired gains, relevance accuracy and adoption decisions.",
    ), {"reproduced": np.asarray(True), **result}


if __name__ == "__main__":
    m.io.save(m.file(9655, "verify"), *report())
