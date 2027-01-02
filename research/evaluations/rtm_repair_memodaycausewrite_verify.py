"""R9626. Independent reconstruction of the physical and statistical evidence."""

import numpy as np
import rtm_repair_memodaycausewrite_data as m
import rtm_repair_memodaymixgain_fit as mix
from rtm_repair_memodayboost_verify import intervals
from rtm_repair_memodaycausewrite_audit import check
from rtm_repair_memodaycausewrite_decisions import contexts, masks, paths
from rtm_repair_memodaycausewrite_fitcheck import check as training
from rtm_repair_memodaycausewrite_legacy import check as legacy
from rtm_repair_memodaycausewrite_pack import unpack
from rtm_repair_memodaycausewrite_replay import replay
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads

eq = np.testing.assert_array_equal


def controls(raw):
    e, u = raw["errors"], raw["unbound"]
    eq(e.shape, (16, 3, 3, 3))
    eq(u.shape, (24, 3))
    if e.min() < 0 or not np.isfinite(e).all() or not np.isfinite(u).all():
        raise ValueError("Invalid physical diagnostic")
    return bool(
        e.max() <= 0.001
        and not e[..., 1:].any()
        and not u[:, 0].any()
        and np.array_equal(u[:, 1], u[:, 2])
    )


def report():
    panel, bank, packed, policy, score = map(m.read, (9617, 9618, 9619, 9624, 9625))
    labels = _labels(panel["index"], 961701).reshape(16, 16, 2)
    ticks, cause, prior = replay(bank)
    for key, v in zip(("ticks", "cause", "prior"), (ticks, cause, prior), strict=True):
        eq(policy[key], v)
    fit = unpack(packed)
    reader = m.previous.pair.read(9486)
    attrs = []
    for i in (0, 1):
        raw = m.read(9622 + i)
        params = m.read(9620 + i)
        head = heads(reader, i)
        eq(paths(raw), policy["scores"][i])
        error = check(raw, params, head)
        old = legacy(
            raw,
            panel,
            head,
            heads(m.previous.read(9590), i),
            mix.read(9598),
            m.previous.writer.read(9553 + i),
            i,
        )
        attrs.append(
            {
                "hooks": controls(raw),
                "scoreError": error,
                "legacyError": old,
                "fitError": training(params, fit, i, head),
            }
        )
    audit = {key: np.stack([row[key] for row in attrs]) for key in attrs[0]}
    context, groups = contexts(
        policy["scores"], ticks, cause, prior, bank["truth"], labels
    )
    eq(score["restored"], np.asarray(True))
    mean = context.mean(-2).sum(-1)
    gain = mean[:, :, :1] - mean
    ci, _ = intervals(context)
    eq(score["mean"], mean)
    eq(score["gain"], gain)
    eq(score["groupSum"], groups)
    eq(score["context"], context)
    np.testing.assert_allclose(score["ci"], ci, atol=1e-10, rtol=0, equal_nan=False)
    for key, value in masks(gain, ci, np.asarray(True)).items():
        eq(score[key], value)
        audit[key] = audit["hooks"] & value
    return {
        "run": 9626,
        "registration": m.REG,
        "sources": [
            m.PINS[n] for n in (9329, 9486, 9553, 9554, 9590, 9598, *range(9617, 9626))
        ],
        "layout": "Integer explanation and source replay. Training objectives and projected signed writes, transfer of graded controls, physical neutral and unbound checks. Recount all arms and paired intervals.",
    }, {"reproduced": np.asarray(True), **audit}


if __name__ == "__main__":
    m.io.save(m.file(9626, "verify"), *report())
