"""R9633. Audit both physical evidence removal and response selection."""

import numpy as np
import rtm_repair_memodaycausesplit_data as m
import rtm_repair_memodaycausewrite_data as prev
from rtm_repair_memodayboost_verify import intervals
from rtm_repair_memodaycausesplit_audit import check
from rtm_repair_memodaycausesplit_decisions import accuracy, masks, paths
from rtm_repair_memodaycausewrite_decisions import contexts
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads

eq = np.testing.assert_array_equal


def controls(raw):
    e, u = raw["errors"], raw["unbound"]
    eq(e.shape, (16, 3, 3, 2))
    eq(u.shape, (24, 3))
    if e.min() < 0 or not np.isfinite(e).all() or not np.isfinite(u).all():
        raise ValueError("Invalid intervention diagnostics")
    return bool(
        e.max() <= 0.001
        and not e[..., 1].any()
        and not u[:, 0].any()
        and np.array_equal(u[:, 1], u[:, 2])
    )


def report():
    policy, first = prev.read(9624), prev.read(9626)
    eq(first["reproduced"], True)
    scores = m.read(9631)["scores"]
    s = m.read(9632)
    labels = _labels(prev.read(9617)["index"], 961701).reshape(16, 16, 2)
    prob, checks, hooks = [], [], []
    for i in range(2):
        current = m.read(9629 + i)
        raw = prev.read(9622 + i)
        eq(paths(policy["scores"][i], current["common"], current["prob"]), scores[i])
        checks.append(
            check(
                current,
                raw,
                prev.read(9620 + i),
                heads(prev.previous.pair.read(9486), i),
                scores[i],
            )
        )
        eq(current["lengths"], raw["lengths"])
        prob.append(current["prob"])
        hooks.append(controls(current) and bool(first["hooks"][i]))
    eq(accuracy(np.stack(prob), labels), s["accuracy"])
    context, groups = contexts(
        scores,
        policy["ticks"],
        policy["cause"],
        policy["prior"],
        prev.read(9618)["truth"],
        labels,
    )
    eq(s["restored"], np.asarray(True))
    mean = context.mean(-2).sum(-1)
    gain = mean[:, :, :1] - mean
    ci, _ = intervals(context)
    eq(s["context"], context)
    eq(s["groupSum"], groups)
    eq(s["mean"], mean)
    eq(s["gain"], gain)
    np.testing.assert_allclose(s["ci"], ci, atol=1e-10, rtol=0, equal_nan=False)
    out = {
        "hooks": np.asarray(hooks),
        "reproduced": np.asarray(True),
        "commonError": np.stack([p[0] for p in checks]),
        "physicalError": np.stack([p[1] for p in checks]),
    }
    for key, value in masks(gain, ci, np.asarray(True)).items():
        eq(s[key], value)
        out[key] = value & out["hooks"]
    return {
        "run": 9633,
        "registration": m.REG,
        "sources": [
            m.PINS[n]
            for n in (
                9486,
                9617,
                9618,
                9620,
                9621,
                9622,
                9623,
                9624,
                9626,
                9629,
                9630,
                9631,
                9632,
            )
        ],
        "layout": "Recomputed common shifts and all matched projections, live selective hook signs and errors. Paired decisions with independently checked R9624 histories and unchanged reader directions.",
    }, out


if __name__ == "__main__":
    m.io.save(m.file(9633, "verify"), *report())
