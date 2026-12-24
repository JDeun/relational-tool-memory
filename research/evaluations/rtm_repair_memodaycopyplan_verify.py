"""R9672. Integer Bellman certificate, observed transcript and site-level audit."""

import numpy as np
import rtm_repair_memodaycopyplan_data as m
import rtm_repair_memodaytrustscale_data as prior
from rtm_repair_memodaycausewrite_replay import infer
from rtm_repair_memodaycopyplan_exact import check
from rtm_repair_memodaycopyplan_replay import replay
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodayprobepriority_verify import intervals
from rtm_repair_memodaytrustscale_counts import contexts

eq = np.testing.assert_array_equal


def report():
    plan, bank, policy, result = map(m.read, range(9668, 9672))
    expected = check(plan["states"], plan["actions"], plan["posterior"])
    np.testing.assert_allclose(plan["expected"], expected, rtol=0, atol=1e-13)
    groups = replay(bank, plan)
    bank_id = np.where((groups == 4).any(-1, keepdims=True), infer(groups), 2)
    strength = bank["old"][:, None, None, None, None, :] * np.rint(
        (1 - 2 * bank["prob"]) * 4
    )
    ix = (9 * bank_id + 4 + strength).astype(np.uint8)
    eq(ix, policy["indices"], strict=True)
    eq(ix[:, :, :, :2], ix[:, :, :, 2:])
    eq(result["restored"], True)
    seal = prior.read(9662)
    hooks = prior.read(9664)["hooks"]
    for i, (doc, seed) in enumerate(
        ((prior.prev.read(9648), 964801), (prior.read(9658), 965801))
    ):
        labels = _labels(doc["index"], seed).reshape(16, 16, 2)
        all_cases = []
        for j in range(3):
            repeated = np.broadcast_to(ix[..., j, :], (6, *ix[..., j, :].shape))
            counted = contexts(seal["scores"][i], repeated, bank["truth"], labels)[
                :, :, :7
            ]
            eq(result["context"][i, :, :, j], counted)
            all_cases.append(counted)
        reference = np.concatenate(
            (all_cases[2], all_cases[0][:, :, :1], all_cases[1][:, :, :1]), axis=2
        )
        np.testing.assert_allclose(
            result["ci"][i], intervals(reference), rtol=0, atol=1e-10, equal_nan=False
        )
        eq(result["gain"][i], (reference[:, :, :1] - reference).sum(-1).mean(-1))
    eq(result["mean"], result["context"].sum(-1).mean(-1))
    for a, c in np.ndindex(3, 3):
        diff = bank["old"][:, None] != bank["truth"]
        error = np.abs(bank["prob"][:, c, :, 1, a] - diff)
        hits = (
            np.count_nonzero(error < 0.5) + np.count_nonzero(error == 0.5) / 2
        ) / 1024
        np.testing.assert_allclose(
            result["metrics"][a, c], [hits, (error**2).sum() / 1024], rtol=0, atol=1e-12
        )
    ns = bank["ns"][:, :, :, 1].reshape(-1, 3, 2)
    eq(result["us"], np.percentile(ns, [50, 95], axis=0) / 1000)
    g = result["gain"]
    lo = result["ci"][..., 0]
    ok = (g[:, :, 0] >= 8) & (lo[:, :, 0] > 0) & (g[:, :, 1] >= -1) & (g[:, :, 2] >= -1)
    eq(result["internal"], ok[:, :, 1:7].all(-1))
    eq(
        result["improves"],
        (g[:, :, 1, 7] >= 1)
        & (lo[:, :, 1, 7] > 0)
        & (g[:, :, 0, 7] >= -1)
        & (g[:, :, 2, 7] >= -1),
    )
    return m.meta(
        9672,
        [9329, 9648, 9658, 9662, 9664, 9668, 9669, 9670, 9671],
        "Exact policy, fresh SQL and per-site predictions independently verified. Improvements require valid R9664 physical diagnostics.",
    ), {
        "reproduced": np.asarray(True),
        "improves": hooks & result["improves"],
        "internal": hooks & result["internal"],
        "expected": expected,
    }


if __name__ == "__main__":
    m.io.save(m.file(9672, "verify"), *report())
