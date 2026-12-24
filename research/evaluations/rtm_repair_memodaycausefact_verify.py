"""R9638. Independently recount the factorial effects and observed transitions."""

import numpy as np
import rtm_repair_memodaycausefact_policy as m
import rtm_repair_memodaycausesplit_data as split
from rtm_repair_memodaycausefact_audit import contexts, intervals
from rtm_repair_memodaycausefact_events import events
from rtm_repair_memodayfocuspair_panel import _labels

eq = np.testing.assert_array_equal


def verify(scores, bank, policy, labels, result):
    for k, v in events(scores, bank, policy, labels).items():
        eq(result[k], v)
    context = contexts(
        scores, policy["ticks"], policy["cause"], policy["prior"], bank["truth"], labels
    )
    eq(result["context"], context)
    totals = context.sum((-1, -2))
    eq(result["mean"], totals / len(bank["old"]))
    a, b, c, d = np.moveaxis(totals, -1, 0)
    eq(
        result["effect"],
        np.stack((a - d, a - b, a - c, c - d, b - d, a - b - c + d), -1)
        / len(bank["old"]),
    )
    gross = result["switch"].sum(-2)
    eq((gross[..., 0] - gross[..., 1]) / 2, a - b)
    np.testing.assert_allclose(
        result["ci"], intervals(context), atol=1e-10, rtol=0, equal_nan=False
    )


def report():
    p = m.original.read(9624)
    scores = np.stack((p["scores"], split.read(9631)["scores"]))
    labels = _labels(m.original.read(9617)["index"], 961701).reshape(16, 16, 2)
    result = m.read(9637)
    verify(scores, m.original.read(9618), p, labels, result)
    for i, study in enumerate((m.original.read(9625), split.read(9632))):
        eq(result["mean"][i, ..., 0], study["mean"][:, :, [0, 3, 4]])
        eq(result["effect"][i, ..., 0, 0], study["gain"][..., 12])
        eq(result["effect"][i, ..., 0, 2], study["gain"][..., 10])
    views = [m.original.read(9626), split.read(9633)]
    return {
        "run": 9638,
        "registration": m.REG,
        "sources": [
            m.PINS[n] for n in (9617, 9618, 9624, 9625, 9626, 9631, 9632, 9633, 9637)
        ],
        "layout": "Rebuilt all four cells by event. Verified transitions and six contrasts. Compatibility with both main studies and physical checks by study and model.",
    }, {"reproduced": np.asarray(True), "hooks": np.stack([v["hooks"] for v in views])}


if __name__ == "__main__":
    m.io.save(m.file(9638, "verify"), *report())
