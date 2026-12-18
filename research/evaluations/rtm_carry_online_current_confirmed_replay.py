"""Compare R2895 prediction path with the original R2878 on a historical panel."""

import sys

import numpy as np
import rtm_carry_online_current_confirmed_frozen as frozen
import torch


def compare(locks):
    torch.set_num_threads(1)
    prior = frozen.prior
    n = 2739
    methods, scalar, indices, _ = prior.prev.material(prior.skip.LOCK)
    old, _ = prior.transfer(locks)
    i = list(prior.read.panels.TRIALS).index(n)
    idx = indices[i]
    pred, _ = prior.prev.forecasts(n, methods, scalar, idx)
    actual, _ = prior.policy.policy(n, pred)
    reference, _ = prior.forecasts(n, old, idx, actual)
    d, stops, pair, live, q, s = prior.read.load(n)
    j = prior.read.panels.archive.inputs(n)[3]
    with np.load(prior.read.PATH) as f:
        u = f["inputs"]
        use = u[:, 1, 3] == 1
        v = f["scores"]
        signals = {
            "gatedDirect": v[frozen.fit.READ.index("direct")][use],
            "relationOff": v[frozen.fit.READ.index("relationOff")][use],
            "0.8B": v[0][use],
        }
        with (
            np.load(frozen.fit.PATH) as w,
            np.load(frozen.read.prior.REFERENCE.PATHS["0.8B"]) as ref,
        ):
            signals["0.8B-fast"] = prior.linear(
                u[use], w["internal"], ref["mixed"], ref["scale"]
            )
        for name, label in prior.PORTS.items():
            with np.load(frozen.PATH.with_name(f"rtm-autoresearch-{label}.npz")) as r:
                signals[name], signals[name + "-fast"] = r["scores"][[0, 2]]
    mapping = np.full(len(u), int(use.sum()))
    mapping[use] = np.arange(use.sum())
    np.testing.assert_array_equal(u[idx], pair)
    now = np.stack(
        [
            frozen.forecasts(d, j, s, q, live, mapping[idx], stop, signals)[0]
            for stop in stops
        ]
    )
    np.testing.assert_array_equal(now, reference)
    print(n, now.shape, now.size, float(abs(now - reference).max()))


if __name__ == "__main__":
    compare(sys.argv[1:])
