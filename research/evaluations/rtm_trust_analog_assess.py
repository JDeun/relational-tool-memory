"""R1823. Check frozen scores against the training bank and assess tool errors."""

import json
import sys

import numpy as np
import rtm_trust_analog_score as grade
import rtm_trust_analog_write as exp
import torch

mem = exp.mem
NAMES = exp.NAMES + mem.NAMES


def evaluate(lock):
    assert grade.prior.seal.sha(exp.PATH) == lock
    assert grade.prior.seal.sha(mem.PATH) == exp.LOCK
    rows, train_y = mem.inputs()
    with (
        np.load(mem.PATH, allow_pickle=False) as bank,
        np.load(exp.PATH, allow_pickle=False) as f,
    ):
        assert str(f["source"]) == exp.LOCK and tuple(f["names"]) == exp.NAMES
        np.testing.assert_array_equal(f["order"], exp.order().numpy())
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        assert f["probe"][0] <= 1e-8 and max(f["probe"][1:]) < 1e-6
        for k in exp.KINDS:
            assert f[k + "W"].shape == (24, 8) and f[k + "Grad"] > 0
            assert f[k + "Trace"].shape == (448,) and np.isfinite(f[k + "Trace"]).all()
        for k, v in mem.prepare().items():
            np.testing.assert_array_equal(bank[k], v)

        def predictions(key):
            pair = rows[key]
            assert f[key + "Checks"].max() <= 1e-8
            x = exp.assemble(
                pair,
                exp.episodes(rows["train"], train_y),
                bank[key + "Index"],
                bank[key + "Distance"],
                "internal",
            )
            p = f[key]
            for j, k in enumerate(exp.NAMES):
                s = torch.from_numpy(f[key + "Score"][j])
                np.testing.assert_allclose(
                    exp.forecast(pair, s), p[:, j], rtol=0, atol=1e-12
                )
                if k in ("direct", "nonlinear"):
                    ref = exp.score(None, x, torch.from_numpy(f[k + "W"]), k)
                    torch.testing.assert_close(s, ref, rtol=0, atol=1e-10)
                if k in ("no_episode", "no_relation"):
                    np.testing.assert_allclose(
                        p[:, j],
                        bank[key][:, mem.NAMES.index("weight")],
                        rtol=0,
                        atol=1e-10,
                    )
            return np.concatenate([p, bank[key]], 1)

        return grade.report(1823, lock, NAMES, predictions, {"flipped", "damaged"})


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
