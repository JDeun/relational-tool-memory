"""R9664. Integer routes, independent counts, direct projections and sampled physical writes."""

import numpy as np
import rtm_repair_memodaymixgain_fit as mix
import rtm_repair_memodaytrustscale_data as m
from rtm_repair_memodaycausewrite_legacy import _probability
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayprobepriority_verify import intervals
from rtm_repair_memodaytrustscale_audit import check
from rtm_repair_memodaytrustscale_counts import contexts, routes

eq = np.testing.assert_array_equal


def physical(raw, panel, idx, i, ref, *, match_first=True, params=None):
    row = {
        k: raw[k][idx]
        for k in ("x", "z", "prob", "grid", "delta", "moved", "live", "errors")
    }
    eq(row["grid"], ref)
    base = m.prev.prev.previous
    head = heads(base.pair.read(9486), i)
    expected = _probability(
        row["x"].reshape(2, 64, 4, -1),
        panel,
        head,
        heads(base.read(9590), i),
        mix.read(9598),
        i,
    )
    np.testing.assert_allclose(
        row["prob"], expected.reshape(16, 16), rtol=0, atol=1e-9, equal_nan=False
    )
    eq(row["prob"] >= 0.5, expected.reshape(16, 16) >= 0.5)
    if match_first and idx == 0:
        first = m.prev.read(9651 + i)
        for k in ("x", "z"):
            eq(first[k], row[k].reshape(first[k].shape))
        eq(first["prob"], row["prob"])
        eq(first["lengths"], raw["lengths"][idx])
    error = check(row, m.prev.prev.read(9620 + i) if params is None else params, head)
    diag, u = row["errors"], raw["unbound"]
    eq(diag.shape, (3, 16, 3))
    eq(u.shape, (24, 3))
    if diag.min() < 0 or not np.isfinite(diag).all() or not np.isfinite(u).all():
        raise ValueError("Invalid live diagnostics")
    ok = (
        diag.max() <= 0.001
        and not diag[..., 1:].any()
        and not u[:, 0].any()
        and np.array_equal(u[:, 1], u[:, 2])
    )
    return error, bool(ok)


def report():
    bank, base, previous = map(m.prev.read, (9649, 9650, 9655))
    policy, seal, result = map(m.read, (9659, 9662, 9663))
    eq(previous["reproduced"], True)
    ix = routes(bank["old"], bank["prob"][..., 4, :], base["p"], base["indices"][0])
    eq(ix, policy["indices"])
    eq(ix, seal["indices"])
    eq(ix[..., :2, :], ix[..., 2:, :])
    eq(result["restored"], True)
    eq(
        result["steps"],
        np.stack(
            [
                np.bincount((ix[0, :, c, :, 1, :] % 9).ravel(), minlength=9)
                for c in range(3)
            ]
        ),
    )
    raw = [m.read(n) for n in (9660, 9661)]
    hooks = np.empty((2, 2), bool)
    errors = np.empty((2, 2, 9))
    for i, (panel, seed) in enumerate(
        ((m.prev.read(9648), 964801), (m.read(9658), 965801))
    ):
        scores = seal["scores"][i]
        for j in range(2):
            errors[i, j], hooks[i, j] = physical(raw[j], panel, i, j, scores[j])
        labels = _labels(panel["index"], seed).reshape(16, 16, 2)
        context = contexts(scores, ix, bank["truth"], labels)
        eq(result["context"][i], context)
        eq(result["mean"][i], context.mean(-2).sum(-1))
        eq(result["mean"][i], result["groups"][i].sum(-1))
        np.testing.assert_allclose(
            result["ci"][i], intervals(context), rtol=0, atol=1e-10, equal_nan=False
        )
    g = result["mean"][:, :, :, :1] - result["mean"]
    eq(g, result["gain"])
    low = result["ci"][..., 0]
    middle = (
        (g[:, :, 1] >= 1) & (low[:, :, 1] > 0) & (g[:, :, 0] >= -1) & (g[:, :, 2] >= -1)
    )
    win = (
        (g[:, :, 0] >= 8) & (low[:, :, 0] > 0) & (g[:, :, 1] >= -1) & (g[:, :, 2] >= -1)
    )
    decisions = {
        "beatsFixed": middle[:, :, 7] & middle[:, :, 8],
        "benefitsFromMix": middle[:, :, 9],
        "direct": win[:, :, 1:6].all(2),
        "internal": win[:, :, 1:6].all(2) & win[:, :, 6],
    }
    for k, v in decisions.items():
        eq(result[k], v)
        decisions[k] = v & hooks & previous["hooks"]
    return m.meta(
        9664,
        [
            9486,
            9590,
            9598,
            9620,
            9621,
            9648,
            9649,
            9650,
            9651,
            9652,
            9655,
            *range(9658, 9664),
        ],
        "Two language panels, separate score checks, all 32 site counts, per-context live projection and delta. Signed controls and original Qwen and Gemma endpoint replay.",
    ), {"reproduced": np.asarray(True), "hooks": hooks, "errors": errors, **decisions}


if __name__ == "__main__":
    m.io.save(m.file(9664, "verify"), *report())
