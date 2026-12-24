"""R9700. Independent spatial, temporal and paired-outcome checks."""

import numpy as np
import rtm_repair_memodaycopyplan_data as plan
import rtm_repair_memodayhinge_data as m
from rtm_repair_memodaycausewrite_replay import infer
from rtm_repair_memodaycopyplan_replay import replay
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodayhinge_audit import check
from rtm_repair_memodayhinge_counts import contexts
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayprobepriority_verify import intervals
from rtm_repair_memodaytrustscale_verify import physical

eq = np.testing.assert_array_equal


def observe(bank, saved, routes, seed):
    group = replay(bank, plan.read(9668), seed)[..., 0, :]
    cause = np.where((group == 4).any(-1, keepdims=True), infer(group), 2)
    old = bank["old"][:, None, None, None, :]
    prob = bank["prob"][..., 0, :]
    sign = np.where(prob < 0.5, old, np.where(prob > 0.5, -old, 0))
    indices = (3 * cause + 1 + sign).astype(np.uint8)
    prior = np.broadcast_to((old + 7).astype(np.uint8), indices.shape)
    for data in (routes, saved):
        eq(indices, data["indices"], strict=True)
        eq(prior, data["prior"], strict=True)
    eq(indices[..., :2, :], indices[..., 2:, :])
    return indices, prior


def validate(scores, raw):
    grid = raw["grid"][0]
    rad = raw["rad_grid"]
    eq(scores.shape, (15, 3, 3, 16, 16))
    np.testing.assert_allclose(rad[2], grid[0], atol=1e-4, rtol=0, equal_nan=False)
    eq(rad[2] > 0, grid[0] > 0)
    for b, d in np.ndindex(3, 3):
        out = scores[:, b, d]
        eq(out[0], rad[0, b, 4 * d])
        eq(out[1:8], grid[:, b, 4 * d])
        eq(out[8], rad[1, b, 4 * d])
        eq(out[9], rad[3, b, 4 * d])
        eq(out[10], rad[0, b, 8 - 4 * d])
        eq(out[11], rad[0, 2, 4 * d])
        eq(out[12], raw["rad_midpoint"] if d != 1 else rad[0, b, 4])
        eq(out[13], rad[0, b, 2 + 2 * d])
        eq(out[14], out[11])


def geometry(raw, panel, i, *, params=None):
    alt = {k[4:]: v for k, v in raw.items() if k.startswith("rad_")}
    alt.update({k: raw[k][0] for k in ("x", "z", "prob")})
    base = m.prev.prev.prev
    head = heads(base.previous.pair.read(9486), i)
    err = check(alt, base.read(9620 + i) if params is None else params, head)
    direct, ok = physical(
        raw, panel, 0, i, raw["grid"][0], match_first=False, params=params
    )
    diag = alt["errors"]
    if diag.shape != (4, 16, 3) or not np.isfinite(diag).all() or diag.min() < 0:
        raise ValueError("Invalid spatial diagnostic")
    return err, direct, ok and diag.max() <= 0.001 and not diag[..., 1:].any()


def report():
    panel, bank, routes, seal, s = map(m.read, (9693, 9694, 9695, 9698, 9699))
    ix, prior = observe(bank, seal, routes, 969401)
    labels = _labels(panel["index"], 969301).reshape(16, 16, 2)
    rows = []
    for i in range(2):
        raw = m.read(9696 + i)
        validate(seal["scores"][i], raw)
        rows.append(geometry(raw, panel, i))
    errors, direct, hooks = map(np.stack, zip(*rows, strict=True))
    context = contexts(seal["scores"], ix, prior, bank["truth"], labels)
    eq(s["context"], context)
    mean = context.mean(-2).sum(-1)
    eq(mean, s["mean"])
    eq(mean, s["groups"].sum(-1))
    eq(s["restored"], True)
    g = mean[:, :, :1] - mean
    eq(g, s["gain"])
    ci = intervals(context)
    np.testing.assert_allclose(s["ci"], ci, atol=1e-10, rtol=0, equal_nan=False)
    retained = np.min(g[:, :, 1], axis=1) >= -1
    wins = (g[:, 0] >= 8) & (ci[:, 0, :, 0] > 0) & (g[:, 1] >= -1) & (g[:, 2] >= -1)
    flags = {
        "retained": retained,
        "improved": retained & (g[:, 1, 1] >= 1) & (ci[:, 1, 1, 0] > 0),
        "internal": wins[:, 2:8].all(1),
    }
    for k, v in flags.items():
        eq(s[k], v)
        flags[k] = v & hooks
    return m.meta(
        9700,
        [9329, 9486, 9590, 9598, 9620, 9621, 9668, *range(9693, 9700)],
        "Verify full SQL traces, causal routing, sampled radius moves, matched projections, all decision grids and independent site counts.",
    ), {
        "reproduced": np.asarray(True),
        "radErrors": errors,
        "errors": direct,
        "hooks": hooks,
        **flags,
    }


if __name__ == "__main__":
    m.io.save(m.file(9700, "verify"), *report())
