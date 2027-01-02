"""R2559. Time only the rate calculation after frozen RTM features are available."""

import json
import sys
from contextlib import redirect_stdout
from time import perf_counter

import numpy as np
import rtm_carry_online_current_pool_stability_score as run
import torch


def benchmark(lock):
    base, one, many = run.stable.load(lock)
    raw, _, _, _ = run.joint.verify(run.gate.cf.SOURCE)
    replay = run.score.trial.prior.replay()
    ctx = run.joint.old.score.test.prepare(replay)
    stop = ctx[4]["internal"]
    idx = (*np.indices(stop.shape), stop)
    _, _, active, b, f = run.prev.inputs(replay, ctx, stop)
    with np.load(run.train.data.PATH) as doc:
        x = doc["test_x"][idx]
    key = run.fit.groups(b, f, x[..., 1, 3].astype(int), stop, active, False)[
        "disagree"
    ]
    z = np.tanh(raw["internal"][idx])
    params = {k: np.asarray(one["internal"][k]) for k in ("centers", "coef")}
    rows = many["internal"]

    def single():
        return run.original.adjust(key, base, z, params)

    def stable():
        return run.combine(base[key], run.rates(key, base, z, rows))[0]

    methods = {"single": single, "stable": stable}
    reference = {k: fn() for k, fn in methods.items()}
    times = {k: [] for k in methods}
    for i in range(10):
        for k in list(methods)[:: 1 if i % 2 == 0 else -1]:
            start = perf_counter()
            result = methods[k]()
            times[k].append(perf_counter() - start)
            np.testing.assert_array_equal(result, reference[k])
    return {
        "run": 2559,
        "train": lock,
        "shape": list(key.shape),
        "schedule": "alarm",
        "seconds": times,
        "median": {k: float(np.median(v)) for k, v in times.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = benchmark(sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
