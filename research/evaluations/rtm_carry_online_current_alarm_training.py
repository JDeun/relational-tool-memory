"""R2352–2353. Freeze training readouts, using held prefixes for numerical audit only."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_alarm_tree_score as bound
import torch

fit = bound.score.train.fit
PATH = fit.PATH.with_name("rtm-autoresearch-2353-training.npz")
NAMES = (*fit.FIT, "linearized")


def train_data():
    utility = fit.data.anchor.reward
    assert fit.model.sha(utility.data.PATH) == utility.SOURCE
    assert fit.model.sha(utility.PATH) == fit.data.SOURCE
    assert fit.model.sha(bound.score.train.PATH) == bound.LOCK
    with (
        np.load(utility.data.PATH) as f,
        np.load(utility.PATH) as r,
        np.load(bound.score.train.PATH) as g,
    ):
        assert str(g["pooling"]) == bound.INPUT and str(r["source"]) == utility.SOURCE
        return f["x"][..., :3, :, :], r["reward"][..., :4], float(g["cut"])


def prepare(path):
    x, _, _ = train_data()
    rows = torch.from_numpy(x.reshape(-1, 2, 8))
    assert rows.shape == (3456, 2, 8)
    assert fit.model.sha(fit.study.INPUT) == fit.study.SOURCE
    with np.load(fit.study.INPUT) as f:
        idx = np.arange(0, 10368, 648)
        probe = torch.from_numpy(f["x"].reshape(-1, 2, 8)[idx])
    reader = fit.model.net.Reader(path)
    before = reader.base.net.ordinary()
    values = []
    errors = []
    checks = []
    with np.load(bound.score.train.PATH) as f, torch.no_grad():
        np.testing.assert_array_equal(f["h"], reader.h[False].numpy())
        assert float(f["scale"]) == reader.scale[False]
        for k in NAMES:
            w = torch.from_numpy(f[k if k in fit.FIT else "internal"])
            if k in ("internal", "rotate"):
                checks.append(fit.audit(reader, rows[::216], w))
            v = torch.cat([fit.tokens(reader, b, w, k) for b in rows.split(256)])
            assert v.isfinite().all() and v.mean(-1).abs().max() < 1e-10
            values.append(v.reshape(128, 9, 3, 4).numpy())
            sample = fit.tokens(reader, probe, w, k).numpy()
            ref = f["tokens"][fit.READ.index(k)].reshape(-1, 4)[idx]
            errors.append(abs(sample - ref).max())
        assert max(errors) < 1e-8
        assert before.shape == (6, 248320) and torch.equal(
            before, reader.base.net.ordinary()
        )
    return {
        "source": np.array(bound.LOCK),
        "train": np.array(fit.data.SOURCE),
        "names": np.array(NAMES),
        "tokens": np.stack(values),
        "checks": np.stack(checks),
        "ordinary": np.array([6, 0]),
        "audit": np.array(errors),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    fit.model.save(PATH, prepare(Path(sys.argv[1])))
