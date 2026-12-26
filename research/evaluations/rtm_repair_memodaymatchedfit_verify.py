"""R9710. Replay matched training, spatial changes and paired bootstrap."""

import numpy as np
import rtm_repair_memodaymatchedfit_data as m
from rtm_repair_memodaycausewrite_pack import unpack
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodayhinge_counts import contexts
from rtm_repair_memodayhinge_seal import assemble
from rtm_repair_memodayhinge_verify import eq, geometry, observe, validate
from rtm_repair_memodaymatchedfit_audit import check
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayprobepriority_verify import intervals
from rtm_repair_memodaytrustscale_verify import physical


def verify_model(raw, panel, i, scores, pack, mask):
    train = m.read(9704 + i)
    fit = check(train, pack, i, heads(m.old.previous.pair.read(9486), i), mask)
    legacy = assemble(raw)
    validate(legacy, raw)
    legacy[12] = legacy[1]
    legacy[1] = raw["pair_grid"][0, :, ::4]
    eq(scores, legacy)
    params = {k: train[k][:, [0, 2, 3]] for k in "ABCVU"}
    err, direct, ok = geometry(raw, panel, i, params=params)
    pair = {**raw, **{k[5:]: v[None] for k, v in raw.items() if k.startswith("pair_")}}
    eq(pair["grid"][0, [1, 2, 3, 4, 6]], raw["grid"][0, [1, 2, 3, 4, 6]])
    paired, live = physical(
        pair,
        panel,
        0,
        i,
        pair["grid"][0],
        match_first=False,
        params={k: train[k][:, 1:] for k in "ABCVU"},
    )
    return fit, err, direct, paired, ok and live


def check_counts(seal, s, ix, prior, bank, labels, hooks):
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
    return flags


def verify(panel, bank, routes, seal, s, raws, seed):
    ix, prior = observe(bank, seal, routes, seed + 100)
    labels = _labels(panel["index"], seed).reshape(16, 16, 2)
    mask = m.read(9703)["mask"]
    pack = unpack(m.old.read(9619))
    rows = [
        verify_model(raws[i], panel, i, seal["scores"][i], pack, mask[i])
        for i in range(2)
    ]
    fit, errors, direct, paired, hooks = map(np.stack, zip(*rows, strict=True))
    flags = check_counts(seal, s, ix, prior, bank, labels, hooks)
    return {
        "reproduced": np.asarray(True),
        "lossErrors": fit,
        "radErrors": errors,
        "errors": direct,
        "pairErrors": paired,
        "hooks": hooks,
        **flags,
    }


def report():
    panel, bank, routes, earlier, valid = map(
        m.prev.read, (9693, 9694, 9695, 9699, 9700)
    )
    seal, s = m.read(9708), m.read(9709)
    raws = [m.read(9706 + i) for i in range(2)]
    for i, raw in enumerate(raws):
        ref = m.prev.read(9696 + i)
        for k in ("prob", "x", "z", "lengths", "steps", "order"):
            eq(raw[k], ref[k], strict=True)
    out = verify(panel, bank, routes, seal, s, raws, 969301)
    cross = np.concatenate([s["context"][:, :, :1], earlier["context"]], axis=2)
    ci = intervals(cross)
    np.testing.assert_allclose(s["crossCi"], ci, atol=1e-10, rtol=0, equal_nan=False)
    g = s["mean"][:, :, :1] - earlier["mean"]
    eq(s["crossGain"][:, :, 1:], g)
    eq(s["crossGain"][:, :, 0], 0)
    trained = (
        (g[:, :2, 0].min(1) >= 1) & (ci[:, :2, 1, 0].min(1) > 0) & (g[:, 2, 0] >= -1)
    )
    eq(trained, s["trained"])
    out["trained"] = trained & out["hooks"] & valid["hooks"]
    return m.meta(
        9710,
        [9329, 9486, 9590, 9598, 9619, 9668, *range(9693, 9701), *range(9703, 9710)],
        "Independent pre/post training, direct readers, physical shifts, SQL restoration, sign counts and paired intervals. Same hidden reports across training variants.",
    ), out


if __name__ == "__main__":
    m.io.save(m.file(9710, "verify"), *report())
