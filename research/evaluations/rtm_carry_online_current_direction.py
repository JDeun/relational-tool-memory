"""R2217–2218. Freeze sign-only endpoint predictions without outcome access."""

import sys

import numpy as np
import rtm_carry_online_current_matched_age_score as previous
import torch

base = previous.trial.base
model = base.model
PATH = base.PATH.with_name("rtm-autoresearch-2218-direction.npz")
NAMES = (
    "arrivalInternal",
    "arrivalDirect",
    "arrivalMLP",
    "alignedInternal",
    "alignedDirect",
    "alignedMLP",
    "positive",
    "negative",
)


def endpoint(q, d, score):
    sign = np.sign(score).astype(np.int8)
    pred = np.clip(q + sign * d, 0, 1)
    return sign, pred


def read(path, lock, use, arrival):
    assert model.sha(path) == lock
    with np.load(path) as f:
        assert str(f["source"]) == previous.prior.controls.gate.scalar.LOCK
        assert tuple(f["names"]) == base.NAMES
        raw = f["raw"][:3]
        score = np.zeros((3, *use.shape))
        score[:, use] = raw[..., 0] - raw[..., 1]
        assert abs(score[:, arrival]).max() < 1e-10
        score[:, arrival] = 0.0
        return score, f["forecast"][:3]


def prepare(lock):
    scalar = previous.prior.controls.gate.scalar
    doc = base.data.load(scalar.LOCK)
    use = doc["test_use"]
    q, d = scalar.inputs(doc, "test_")
    arrival = use & (doc["test_x"][..., 1, 6] == 0)
    a, p = read(base.PATH, previous.elapsed.LOCK, use, arrival)
    b, r = read(previous.trial.PATH, lock, use, arrival)
    raw = np.concatenate((a, b))
    np.testing.assert_allclose(
        np.clip(q + np.tanh(raw) * d, 0, 1), np.concatenate((p, r)), rtol=0, atol=1e-12
    )
    score = np.concatenate((raw, use[None].astype(float), -use[None].astype(float)))
    sign, pred = endpoint(q, d, score)
    with np.load(base.data.trial.inputs.PATH) as f:
        for arr in (*sign, *pred):
            assert (
                base.data.trial.inputs.twin.prior.prefix.audit(
                    arr, f["test_steps"], f["test_flips"]
                )[1]
                < 1e-10
            )
    return {
        "source": np.array(lock),
        "arrival": np.array(previous.elapsed.LOCK),
        "names": np.array(NAMES),
        "sign": sign,
        "endpoint": pred,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
