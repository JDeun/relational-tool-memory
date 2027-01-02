"""R1830. Freeze competing hypotheses and readouts for both outcomes of a check."""

import hashlib

import numpy as np
import rtm_trust_analog_policy as policy
import torch

trial, mem = policy.trial, policy.mem
LOCK = "0a93df9944f201b94bce9c27d19c31fa9773ca68f87b2260669477440fca352e"
CHOICES = "eb2c536ee49b2908489d1601a3a3202a2eda46e14af3730e6eba2bd4a99cbd9a"
PATH = mem.data.root / "rtm-autoresearch-1830-posterior.npz"
PRIOR = (0.0, 0.5)
# First row is a clean transmission. Others have one flipped training outcome.
TOGGLE = np.vstack([np.arange(1, 8), trial.NEXT])
HIT = np.eye(8, dtype=bool)[:, None, 1:]


def posterior(shown, m, pi):
    assert 0 <= pi < 1 and np.isin(shown, [0, 1]).all()
    likelihood = np.where(shown, m, 1 - m).clip(1e-6, 1 - 1e-6)
    odds = (1 - pi) / 7 * (1 - likelihood) / likelihood
    mass = np.concatenate([np.full_like(odds[..., :1], pi), odds], -1)
    return mass / mass.sum(-1, keepdims=True)


def decision(r, h, var):
    assert h.shape == r.shape and h.shape[-1] == 8
    assert np.isfinite(h).all() and (var >= 0).all()
    before = (r * h).sum(-1, keepdims=True)
    yes = h[..., 1:]
    # Explicit leave-one-out summation avoids cancellation at near-certain odds.
    exclude = np.ones((8, 7)) - np.eye(8)[:, 1:]
    rest = r @ exclude
    assert (rest > 0).all()
    no = (r * h) @ exclude / rest
    prob = r[..., 1:]
    value = var[..., None] * prob / rest * (yes - before) ** 2
    old = var[..., None] * prob * (yes - h[..., :1]) ** 2
    choices = np.stack([x.argmax(-1) for x in (value, prob, old)]).astype(np.uint8)
    np.testing.assert_allclose(
        prob * yes + rest * no, np.broadcast_to(before, no.shape), atol=1e-12, rtol=0
    )
    return choices, before, yes, no


def states(pair, training, y, index):
    m = training[0][2, ..., 1::2].sum(-1).ravel()[index]
    display = np.logical_xor(y[index].astype(bool), trial.MASKS[:8, None, :])
    probabilities = [posterior(display, m, pi) for pi in PRIOR]
    np.testing.assert_allclose(
        probabilities[0][1:, :, 1:],
        policy.observations(training, y, index),
        rtol=0,
        atol=1e-14,
    )
    for e in mem.proj.RATES:
        _, u, c, cap = mem.proj.components(*pair, e)
        yield e, cap, (c * u**2).sum(0).ravel(), probabilities


def predict(s, cap, var, prob):
    scales = policy.strengths(s, cap)
    h = np.concatenate([scales[:8, :, None], scales[TOGGLE].transpose(0, 2, 1)], 2)
    return decision(prob, h, var)


def digest(values):
    checksum = hashlib.sha256()
    for x in values:
        checksum.update(np.ascontiguousarray(x, dtype="<f8").tobytes())
    return checksum.hexdigest()


def prepare():
    assert (
        mem.data.seal.sha(trial.PATH) == LOCK
        and mem.data.seal.sha(policy.PATH) == CHOICES
    )
    assert mem.data.seal.sha(mem.PATH) == trial.exp.LOCK
    rows, y = mem.inputs()
    doc = {
        "source": np.array([LOCK, CHOICES]),
        "priors": np.array(PRIOR),
        "arms": np.array(trial.ARMS),
        "toggle": TOGGLE,
    }
    with (
        np.load(trial.PATH, allow_pickle=False) as f,
        np.load(mem.PATH, allow_pickle=False) as b,
        np.load(policy.PATH, allow_pickle=False) as old,
    ):
        for key in mem.study.KEYS:
            a = np.zeros((3, 2, 6, 3, 8, 1792), np.uint8)
            hashes = np.empty((3, 2, 6), dtype="U64")
            values = f[key]
            ref = old[key]
            for i, (_, cap, var, prob) in enumerate(
                states(rows[key], rows["train"], y, b[key + "Index"])
            ):
                for j, r in enumerate(prob):
                    for k, s in enumerate(values):
                        choices, before, yes, no = predict(s, cap, var, r)
                        a[i, j, k] = choices
                        hashes[i, j, k] = digest((before, yes, no))
                        if j == 0:
                            np.testing.assert_array_equal(choices[1, 1:], ref[i, k, 1])
                            np.testing.assert_array_equal(choices[2, 1:], ref[i, k, 0])
            doc[key] = a
            doc[key + "Hashes"] = hashes
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    mem.data.pairs.base.save(prepare(), PATH)
