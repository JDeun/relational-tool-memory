"""R2372–2373. Project the experience–relation interaction onto old-rule information."""

import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_current_alarm_rule as rule
import torch

fit, info = rule.fit, rule.info
PATH = rule.PATH.with_name("rtm-autoresearch-2373-rule.npz")


def load(lock):
    assert fit.model.sha(rule.PATH) == lock
    rule.direction.value.load(rule.direction.SOURCE)
    pools = []
    with (
        np.load(rule.PATH) as f,
        np.load(info.PATH) as ref,
        np.load(rule.timeline.PATH) as g,
    ):
        assert str(f["source"]) == rule.direction.SOURCE
        for k, n in (("", 128), ("test_", 384)):
            flips = g[k + "flips"]
            checks = f[k + "checks"]
            assert len(checks) == n // 32 * 6 and abs(checks).max() < 1e-9
            first, idx = rule.indices(flips)
            raw = f[k + "joint"]
            assert raw.shape == (len(first), 3, 2, 4, 99)
            a = raw[idx]
            assert a.shape == (n, 9, 3, 2, 4, 99)
            err = rule.check(a, flips, ref[k + "joint"])
            np.testing.assert_allclose(err, f[k + "marginal"], atol=1e-13, rtol=0)
            u, v, errors = rule.contribution(a)
            for s, x in (("errors", errors), ("u", u), ("total", v)):
                np.testing.assert_allclose(x, f[k + s], atol=1e-13, rtol=0)
            if not k:
                tau = info.quantile(rule.magnitude(u), 0.5)
                cut = info.quantile(v, 0.85)
                assert tau == float(f["tau"]) and cut == float(f["cut"])
            pool = rule.weights(u, tau)
            assert (
                abs(pool.sum(-1)).max() < 1e-12 and abs(pool).sum(-1).max() <= 1 + 1e-12
            )
            pools.append(torch.from_numpy(pool))
    return (*pools, v, cut)


if __name__ == "__main__":
    torch.set_num_threads(4)
    training, held, _, _ = load(sys.argv[2])
    fit.run(
        Path(sys.argv[1]),
        pooling=(training, held, sys.argv[2]),
        output=PATH,
        signed=True,
    )
