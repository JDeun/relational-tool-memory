"""R2222. Audit the training coefficients and apply to locked development signs."""

import sys

import numpy as np
import rtm_carry_online_current_asymmetric as trial
import torch

model = trial.model
PATH = trial.PATH.with_name("rtm-autoresearch-2222-asymmetric.npz")
SIGNS = "e1965f24ba9973c8f75812ec46c0353ebe6fc91301343fa24663c531e55230f5"
ALIGNED = "abc1e3508c43b14e5f042fe49a2a9a7d415f92097e7b0bdc75f72c170cd7fbe1"


def weights(doc, lock):
    assert model.sha(trial.PATH) == lock
    with np.load(trial.PATH) as f:
        assert str(f["source"]) == trial.scalar.LOCK
        assert tuple(f["names"]) == trial.NAMES and tuple(f["weights"]) == trial.LOCKS
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (2, 6) and abs(f["checks"]).max() < 1e-8
        raw = f["raw"]
        for i, arm in enumerate((trial.base, trial.age)):
            assert model.sha(arm.WEIGHTS) == trial.LOCKS[i]
            x = arm.pairs(doc["x"], doc["use"])
            with np.load(arm.WEIGHTS) as g:
                z = model.write(x.flatten(0, 1), torch.from_numpy(g["direct"]))
                a = z[..., 0] * z[..., 1]
                b = a[:, ::2] - a[:, 1::2]
                ref = (b[:, 3] - b.mean(-1)).reshape(-1, 2)
                mlp = trial.base.data.fit.scores(
                    None, x, "mlp", torch.from_numpy(g["mlp"])
                )
                for k, v in enumerate((ref, mlp), 1):
                    np.testing.assert_allclose(
                        raw[3 * i + k], v.numpy(), atol=1e-10, rtol=0
                    )
        for k, v in trial.calibrate(doc, raw).items():
            np.testing.assert_array_equal(f[k], v)
        return f["strength"]


def prepare(lock):
    doc = trial.base.data.load(trial.scalar.LOCK)
    a = weights(doc, lock)
    assert model.sha(trial.previous.PATH) == SIGNS
    with np.load(trial.previous.PATH) as f:
        assert str(f["source"]) == ALIGNED and tuple(f["names"][:6]) == trial.NAMES
        sign = f["sign"][:6]
        assert np.isin(sign, (-1, 0, 1)).all()
    q, d = trial.scalar.inputs(doc, "test_")
    x = np.stack([trial.apply(q, d, s, v) for s, v in zip(sign, a, strict=True)])
    assert x.shape == (6, 384, 9, 64) and np.isfinite(x).all()
    with np.load(trial.base.data.trial.inputs.PATH) as f:
        for pred in x:
            assert (
                trial.base.data.trial.inputs.twin.prior.prefix.audit(
                    pred, f["test_steps"], f["test_flips"]
                )[1]
                < 1e-10
            )
    return {
        "source": np.array(lock),
        "signs": np.array(SIGNS),
        "names": np.array(trial.NAMES),
        "strength": a,
        "forecast": x,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
