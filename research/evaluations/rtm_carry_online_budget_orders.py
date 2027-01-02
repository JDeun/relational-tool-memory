"""R3313–3319. Matched repeats changing only the order of training histories."""

import json
import sys
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_refresh as trial
import torch

fit = trial.fit
data = trial.data
SEEDS = tuple(range(331301, 331306))
STAGES = ("initial", "refresh")


def output(seed, folder=data.root):
    return folder / f"rtm-autoresearch-{3315 + SEEDS.index(seed)}-order.npz"


def stages(d, rows):
    first, idx = np.unique(rows[5:].reshape(-1, 16), axis=0, return_inverse=True)
    last, index, pos = trial.update.update(d, rows)
    with np.load(fit.PATH) as f, np.load(trial.update.PATH) as g:
        assert (
            data.sha(fit.PATH) == trial.update.SOURCE
            and data.sha(trial.update.PATH)
            == "dd4ef7026093771e32c78fc688b95e4b8aad16838e997b143f9cb2518c54b8f1"
        )
        np.testing.assert_array_equal(first, f["unique"])
        np.testing.assert_array_equal(idx.reshape(2, 2, 256, 9), f["index"])
        np.testing.assert_array_equal(last, g["unique"])
        np.testing.assert_array_equal(index, g["index"])
        np.testing.assert_array_equal(pos, g["positions"])
    return tuple(torch.from_numpy(x.reshape(-1, 2, 8)) for x in (first, last))


def train(seed, reader, ordinary, batch, tests, path):
    with patch.object(fit, "SEED", seed):
        order = fit.order()
        np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(2560))
        doc = {
            "seed": np.array(seed),
            "source": np.array(fit.prev.LOCK),
            "order": order,
            "inputs": np.array([data.sha(fit.PATH), data.sha(trial.update.PATH)]),
        }
        times = {"fit": {}}
        for k in fit.base.FIT:
            start = perf_counter()
            doc["w_" + k], doc["loss_" + k] = fit.train(reader, batch, k)
            times["fit"][k] = perf_counter() - start
        for name, test in zip(STAGES, tests, strict=True):
            times[name] = {"read": {}}
            stage = {"w_" + k: doc["w_" + k] for k in fit.base.FIT}
            fit.base.predict(reader, stage, test, times[name])
            for key in ("audit", *fit.base.base.KINDS):
                doc[name + "_" + key] = stage[key]
        assert torch.equal(ordinary, reader.base.net.ordinary())
        doc["ordinary"] = np.array([6, 0])
        fit.model.save(path, doc)
        with path.with_suffix(".json").open("x") as f:
            print(json.dumps(times, indent=2, sort_keys=True, allow_nan=False), file=f)


def run(path, folder):
    d, rows = fit.inputs()
    batch = fit.training(d, rows)
    tests = stages(d, rows)
    reader = fit.model.net.Reader(path)
    ordinary = reader.base.net.ordinary()
    assert ordinary.shape == (6, 248320)
    with np.load(fit.base.rank.PATH) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
    for seed in SEEDS:
        out = output(seed, folder)
        if out.exists():
            with np.load(out) as f:
                assert int(f["seed"]) == seed and out.with_suffix(".json").exists()
            continue
        print("start", seed, flush=True)
        train(seed, reader, ordinary, batch, tests, out)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else data.root)
