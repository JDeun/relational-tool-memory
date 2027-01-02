"""R9643. Integer optimum, replayed policies and answer checks on new histories."""

import numpy as np
import rtm_repair_memodaycausedp_data as m
import rtm_repair_memodaycausesplit_data as split
import rtm_repair_memodaycausewrite_data as orig
from rtm_repair_memodaycausedp_exact import check
from rtm_repair_memodaycausedp_replay import replay
from rtm_repair_memodaycausefact_audit import contexts
from rtm_repair_memodayfocuspair_panel import _labels

eq = np.testing.assert_array_equal


def verify(s, scores, routes, truth, labels, ns):
    ticks, cause, prior = routes
    panels = []
    for arm in (0, 1):
        panels.append(
            contexts(scores, ticks[arm], cause[arm], prior[arm], truth, labels)[
                ..., 0, :, :
            ]
        )
    context = np.stack(panels, 3)
    eq(s["context"], context)
    eq(s["mean"], context.sum((-1, -2)) / len(truth))
    eq(s["restored"], True)
    for j, k in np.ndindex(2, 2):
        selected = cause[j, :, k, :, 1, 0]
        explanation = (
            np.count_nonzero(selected[:, 0] == 0)
            + np.count_nonzero(selected[:, 1] == 1)
            + np.count_nonzero(selected == 2) / 2
        ) / (2 * len(truth))
        eq(s["explanation"][j, k], explanation)
        source = ticks[j, :, k, :, 1, :]
        hits = ((source == 0) & (truth == -1)) | ((source == 2) & (truth == 1))
        eq(
            s["sourceHits"][j, k],
            (hits.sum() + (source == 1).sum() / 2) / (2 * len(truth)),
        )
        values = ns[:, k, :, 1, j].reshape(-1, 2)
        eq(s["medianNs"][j, k], np.median(values, axis=0))
        np.testing.assert_allclose(
            s["p95Ns"][j, k], np.percentile(values, 95, axis=0), rtol=1e-12
        )
    rng = np.random.default_rng(946101)

    def counts(n):
        return np.array(
            [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(4096)],
            float,
        )

    hist, ctx = counts(len(truth)), counts(16)
    ci = np.empty_like(s["ci"])
    gain = np.empty_like(s["gain"])
    for idx in np.ndindex(2, 2, 2):
        before, after = context[idx]
        for j in range(5):
            pair = after[j] - before[j] if j < 3 else after[0] - after[j - 2]
            gain[(*idx, j)] = pair.sum() / len(truth)
            boot = ((hist @ pair) * ctx).sum(-1) / len(truth)
            ci[(*idx, j)] = np.percentile(boot, [2.5, 97.5])
    eq(s["gain"], gain)
    np.testing.assert_allclose(s["ci"], ci, rtol=0, atol=1e-10)
    valid = (ci[:, :, 0, :, 0] > 0) & (gain[:, :, 1] >= -1)
    eq(s["better"], valid[:, :, :3] & (gain[:, :, 0, :3] >= 1))
    eq(s["direct"], (valid[:, :, 3:] & (gain[:, :, 0, 3:] >= 8)).all(-1))


def report():
    plan, bank, policy, result = map(m.read, (9639, 9640, 9641, 9642))
    eq(check(plan["states"], plan["actions"]), plan["accuracy"])
    eq(
        [m.model.best(tuple(row.tolist()))[1] for row in plan["states"]],
        plan["standard"],
    )
    routes = replay(bank, plan)
    for k, v in zip(("ticks", "cause", "prior"), routes, strict=True):
        eq(policy[k], v)
    scores = np.stack([orig.read(9624)["scores"], split.read(9631)["scores"]])
    labels = _labels(orig.read(9617)["index"], 961701).reshape(16, 16, 2)
    verify(result, scores, routes, bank["truth"], labels, bank["ns"])
    hooks = np.stack([orig.read(9626)["hooks"], split.read(9633)["hooks"]])
    return {
        "run": 9643,
        "registration": m.REG,
        "sources": [
            m.PINS[n]
            for n in (9329, 9617, 9624, 9626, 9631, 9633, 9639, 9640, 9641, 9642)
        ],
        "layout": "Integer evidence optimum, SQL replay and all answer comparisons. Decisions masked by the corresponding physical checks.",
    }, {
        "reproduced": np.asarray(True),
        "better": result["better"] & hooks[..., None],
        "direct": result["direct"] & hooks,
    }


if __name__ == "__main__":
    m.io.save(m.file(9643, "verify"), *report())
