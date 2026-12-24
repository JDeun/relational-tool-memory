"""R9647. Verify that fallback reads no hidden flags or outcome labels."""

import numpy as np
import rtm_repair_memodaycausesafe_policy as m
import rtm_repair_memodaycausesplit_data as split
import rtm_repair_memodaycausewrite_data as orig
from rtm_repair_memodaycausesafe_audit import replay
from rtm_repair_memodaycausesafe_contexts import contexts, intervals
from rtm_repair_memodayfocuspair_panel import _labels

eq = np.testing.assert_array_equal


def check(policy, data, inputs, truth, labels, scores):
    hard, cause, prior, seen = inputs
    eq(policy["diverse"], seen[..., 0])
    eq(data["coverage"], seen[..., 1, 0].sum(0))
    eq(data["coverage"][1], 0)
    eq(data["restored"], True)
    for j in range(5):
        active = np.ones_like(seen)
        bank_new = (seen, active, ~active, seen, active)[j]
        source_new = (seen, active, ~active, active, seen)[j]
        eq(policy["indices"][j] // 3, np.where(bank_new, cause, 2))
        eq(policy["indices"][j] % 3, np.where(source_new, hard, prior))
    context = contexts(scores, *inputs, truth, labels)
    eq(data["context"], context)
    mean = context.sum((-1, -2)) / len(truth)
    gain = mean[..., :1] - mean[..., 1:]
    eq(data["mean"], mean)
    eq(context[:, :, 1, :, 0], context[:, :, 1, :, 2])
    eq(data["gain"], gain)
    ci = intervals(context)
    np.testing.assert_allclose(data["ci"], ci, atol=1e-10, rtol=0, equal_nan=False)
    eq(
        data["useful"],
        (gain[:, :, 1, :, 0] >= 1)
        & (ci[:, :, 1, :, 0, 0] > 0)
        & (gain[:, :, 0, :, 0] >= -1),
    )


def report():
    bank, policy, result = map(m.read, (9644, 9645, 9646))
    inputs = replay(bank)
    labels = _labels(orig.read(9617)["index"], 961701).reshape(16, 16, 2)
    scores = np.stack((orig.read(9624)["scores"], split.read(9631)["scores"]))
    check(policy, result, inputs, bank["truth"], labels, scores)
    valid = np.stack((orig.read(9626)["hooks"], split.read(9633)["hooks"]))
    return {
        "run": 9647,
        "registration": m.REG,
        "sources": [
            m.PINS[n] for n in (9329, 9617, 9624, 9626, 9631, 9633, 9644, 9645, 9646)
        ],
        "layout": "Independent probe replay, discordance by actual site pairs, all fallback routes and paired inference. Require exact prior equality for fully shared errors.",
    }, {"reproduced": np.asarray(True), "useful": valid[..., None] & result["useful"]}


if __name__ == "__main__":
    m.io.save(m.file(9647, "verify"), *report())
