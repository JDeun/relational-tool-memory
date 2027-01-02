"""R3077. Derive neutral and paired evidence on new signed histories without any target access."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_increment_inputs as data
import rtm_carry_online_current_pool_response_transfer_score as previous
import torch

read = previous.read
fit, model = read.fit, read.fit.model
panels = read.panels
ref = panels.archive.reference
PATH = data.PATH.with_name("rtm-autoresearch-3077-evidence.npz")
EXPORT = PATH.with_name("rtm-autoresearch-3077-transfer-input.npz")


def inputs():
    with np.load(data.PATH) as f:
        data.verify(f)
        d = {k: f[k] for k in f.files}
    x, j, _ = ref.source.data.features(d["x"], d["grid"], d["steps"], d["flips"])
    assert x.shape == (256, 9, 4, 2, 8)
    for t in range(4):
        stop = np.full(j.shape[:2], t)
        expected = ref.source.data.score.previous.choices(d["grid"], stop, {})[
            "updated"
        ]
        np.testing.assert_array_equal(j[:, :, t], expected)
    np.testing.assert_array_equal(x[..., 1, 3], (d["flips"][..., None] >> j) & 1)
    return d, x, j


def prepare():
    d, _x, j = inputs()
    with patch.object(ref, "panel", data.panel):
        combined, checks = ref.reg.collect(
            ref.rows(), d["steps"], d["flips"], j, ref.baseline(d, j)
        )
    with patch.object(panels, "TRIALS", {3086: SimpleNamespace(panel=data.panel)}):
        v, s, c = panels.compute(3086, d, j, combined)
    return {
        "source": np.array(model.sha(data.PATH)),
        "j": j,
        "combined": combined,
        "checks": np.array(checks),
        "evidence": v,
        "stats": s,
        "audit": c,
    }


def load():
    d, x, j = inputs()
    with np.load(PATH) as r:
        assert str(r["source"]) == model.sha(data.PATH)
        np.testing.assert_array_equal(j, r["j"])
        v, s, q = r["evidence"], r["stats"], r["combined"]
        for k, n in (("checks", 3), ("audit", 4)):
            c = r[k]
            assert (
                c.shape == (n + 2,)
                and abs(c[:n]).max() < 1e-11
                and c[n] > 0
                and c[n + 1] < 1e-10
            )
    assert v.shape == (256, 9, 4, 64, 4) and s.shape == (*v.shape[:-1], 2, 4)
    np.testing.assert_allclose(s.sum(-2), q, atol=1e-11, rtol=0)
    baseline = ref.baseline(d, j)
    for a in (q, s[..., 0, :], s[..., 1, :]):
        ref.reg.validate(a, d["base"][:, :, None], baseline)
    p, other, h, w = np.moveaxis(v, -1, 0)
    assert v.min() >= 0 and v.max() <= 1 + 1e-11
    np.testing.assert_allclose(h, p * w + (1 - w) * other, atol=1e-11, rtol=0)
    t = np.arange(64)
    steps = d["steps"]
    obs = (t == steps[:, :, None]).any(1)[:, None, None, :] & (
        t >= steps[:, None, :4, None] + 2
    )
    np.testing.assert_array_equal(w > 0, np.broadcast_to(obs, w.shape))
    np.testing.assert_allclose(p, s[..., 0, 2] * obs, atol=1e-11, rtol=0)
    e, live = fit.evidence(v)
    pair = fit.rows(x, e)
    # Every neutral record is needed before the first subsequent observation.
    # Only delivery errors can affect the shared late MLP6 via a nonzero difference.
    pair[..., 0, 1, 4] *= x[..., 1, 3]
    u, idx = np.unique(pair.reshape(-1, 2, 8), axis=0, return_inverse=True)
    ix = idx.reshape(*x.shape[:-2], 2)
    np.testing.assert_array_equal(u[ix], pair)
    assert not u[ix[..., 1]][..., 1, 4].any()
    return d, j, s, q, live, u, ix


def export(u):
    assert model.sha(fit.PATH) == read.locked.LOCK
    with np.load(fit.PATH) as w:
        return {
            "x": u,
            "w": w["internal"],
            "source": np.array(model.sha(PATH)),
            "train": np.array(read.locked.LOCK),
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists() and not EXPORT.exists()
    model.save(PATH, prepare())
    u = load()[-2]
    model.save(EXPORT, export(u))
    print(len(u), model.sha(EXPORT))
