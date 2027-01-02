"""R9715. Recompute the two-source contrast and both families of decisions."""

import numpy as np
import rtm_repair_memodayoddread_data as m
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodayhinge_counts import contexts
from rtm_repair_memodayhinge_verify import eq
from rtm_repair_memodayprobepriority_verify import intervals


def verify(panel, bank, seal, base, ref, s, raws, hooks, seed):
    for key in ("indices", "prior"):
        eq(base[key], seal[key])
    for i in range(2):
        ref_grid = base["scores"][i].astype(float)
        pred = ref_grid.copy()
        for arm, b, d in np.ndindex(15, 3, 3):
            if arm == 7 or d == 1:
                continue
            idx = raws[i]["prob"][0] >= 0.5
            row = ref_grid[arm, b]
            pred[arm, b, d][idx] = row[d][idx] - row[::2].mean(0)[idx]
        eq(pred.astype(np.float32), seal["scores"][i])
    labels = _labels(panel["index"], seed).reshape(16, 16, 2)
    ct = contexts(seal["scores"], base["indices"], base["prior"], bank["truth"], labels)
    eq(ct, s["context"])
    eq(s["mean"], ct.mean(-2).sum(-1))
    eq(s["mean"], s["groups"].sum(-1))
    eq(s["restored"], True)
    combined = np.concatenate([ct, ref["context"]], axis=2)
    mean = combined.mean(-2).sum(-1)
    g = mean[:, :, :1] - mean
    ci = intervals(combined)
    for idx, stem in ((np.arange(15), ""), (np.r_[0, 15:30], "cross")):
        eq(g[:, :, idx], s["crossGain" if stem else "gain"])
        np.testing.assert_allclose(
            ci[:, :, idx],
            s["crossCi" if stem else "ci"],
            atol=1e-10,
            rtol=0,
            equal_nan=False,
        )
    passed = (g[:, 0] >= 8) & (ci[:, 0, :, 0] > 0) & (g[:, 1:].min(1) >= -1)
    kept = g[:, :, 1].min(1) >= -1
    flags = {
        "retained": kept,
        "improved": kept & (g[:, 1, 1] >= 1) & (ci[:, 1, 1, 0] > 0),
        "internal": passed[:, 2:8].all(1),
        "better": (g[:, :2, 15].min(1) >= 1)
        & (ci[:, :2, 15, 0].min(1) > 0)
        & (g[:, 2, 15] >= -1),
        "vsBase": passed[:, 17:23].all(1),
    }
    for k, v in flags.items():
        eq(s[k], v)
        flags[k] = v & hooks
    return {"reproduced": np.asarray(True), "hooks": hooks, **flags}


def report():
    out = verify(
        m.prev.prev.read(9693),
        m.prev.prev.read(9694),
        m.read(9713),
        m.prev.read(9708),
        m.prev.read(9709),
        m.read(9714),
        [m.prev.read(n) for n in (9706, 9707)],
        m.prev.read(9710)["hooks"],
        969301,
    )
    return m.meta(
        9715,
        [9693, 9694, *range(9706, 9711), 9713, 9714],
        "Reconstruct centered scores, response counts, all intervals and thresholds. Physical preconditions inherited from R9710.",
    ), out


if __name__ == "__main__":
    m.io.save(m.file(9715, "verify"), *report())
