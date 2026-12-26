"""R2344–2345. Learn identical writes with prospective cause-resolution weights."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_alarm_resolution as info
import torch

fit = info.fit
PATH = fit.PATH.with_name("rtm-autoresearch-2345-value.npz")


def load(lock):
    assert fit.model.sha(info.PATH) == lock
    with np.load(info.PATH) as f, np.load(info.timeline.PATH) as g:
        assert str(f["source"]) == info.SOURCE == info.timeline.sha(info.timeline.PATH)
        assert str(f["features"]) == fit.data.anchor.reward.SOURCE
        tau = float(f["tau"])
        cut = float(f["cut"])
        x, held, _, _ = fit.data.anchor.load(fit.data.SOURCE)
        out = []
        for key, rows in (("", x), ("test_", held)):
            n = len(rows)
            a = f[key + "joint"]
            assert a.shape == (n, 9, 3, 2, 4)
            errors = f[key + "checks"]
            assert len(errors) == n // 32 * 6 and abs(errors).max() < 1e-9
            marg = info.verify(a, rows[..., :3, :, :].numpy(), g[key + "flips"])
            np.testing.assert_allclose(f[key + "marginals"], marg, atol=1e-13, rtol=0)
            v = info.value(a)
            np.testing.assert_array_equal(v, f[key + "value"])
            if not key:
                assert info.quantile(v.sum(-1), 0.5) == tau
                assert info.quantile(v.sum(-1), 0.85) == cut
            out.append(torch.from_numpy(info.weights(v, tau)))
        return (*out, v.sum(-1), cut)


if __name__ == "__main__":
    torch.set_num_threads(4)
    training, held, _, _ = load(sys.argv[2])
    fit.run(Path(sys.argv[1]), pooling=(training, held, sys.argv[2]), output=PATH)
