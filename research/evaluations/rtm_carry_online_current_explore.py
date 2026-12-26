"""R2227–2228. Preassign one review per training history and fix read counts."""

import numpy as np
import rtm_carry_online_current_matched_age as age
import rtm_carry_online_current_scalar as scalar
import torch

base = age.base
data = base.data
model = base.model
PATH = base.PATH.with_name("rtm-autoresearch-2228-exploration.npz")
BUDGET = 9403


def schedule(steps, flips):
    chosen = np.random.default_rng(222701).integers(8, size=len(steps))
    j = np.broadcast_to(chosen[:, None], flips.shape)
    start = steps[np.arange(len(steps)), chosen]
    lag = np.broadcast_to(np.arange(64) - start[:, None, None] - 2, (*j.shape, 64))
    wrong = ((flips >> j) & 1) != 0
    return j, lag, wrong


def sample(use, count=BUDGET):
    chosen = np.random.default_rng(222801).choice(
        np.flatnonzero(use), count, replace=False
    )
    mask = np.zeros_like(use)
    mask.flat[chosen] = True
    return mask


def verify(doc, steps, flips, original):
    j, lag, wrong = schedule(steps, flips)
    use = doc["use"]
    np.testing.assert_array_equal(j, doc["choices"])
    np.testing.assert_array_equal(use, (lag >= 0) & ~wrong[..., None])
    np.testing.assert_array_equal(doc["mask"], sample(use))
    assert doc["mask"].sum() == original["use"].sum() == BUDGET
    assert not (doc["mask"] & ~use).any()
    np.testing.assert_array_equal(doc["base"], original["base"])
    before = lag < 0
    np.testing.assert_array_equal(doc["keep"][before], doc["base"][before])
    common = original["choices"] == j
    for k in ("x", "keep", "use"):
        np.testing.assert_array_equal(doc[k][common], original[k][common])
    for arr in (doc["x"], use.astype(float), doc["keep"], doc["base"]):
        assert data.trial.inputs.twin.prior.prefix.audit(arr, steps, flips)[1] < 1e-10


def prepare():
    original = data.load(scalar.LOCK)
    x, _, _, _ = data.anchor.load(data.REWARD)
    with np.load(data.trial.inputs.PATH) as f:
        steps, flips = f["steps"], f["flips"]
        recovered = f["stats"][f["idx"][..., 0], :, 0]
    choices, lag, wrong = schedule(steps, flips)
    p, q, u = data.train_paths(steps, flips, choices, lag, wrong)
    values, use = data.features(x.numpy(), choices, lag, wrong, p, q, u, recovered)
    doc = {
        "source": np.array(scalar.LOCK),
        "choices": choices,
        "base": p,
        "keep": q,
        "x": values,
        "use": use,
        "mask": sample(use),
    }
    verify(doc, steps, flips, original)
    print(
        "eligible",
        use.sum(),
        "retained",
        doc["mask"].sum(),
        "histories",
        doc["mask"].any((1, 2)).sum(),
    )
    return doc


def load(lock, original):
    assert model.sha(PATH) == lock
    with np.load(PATH) as f:
        doc = {k: f[k] for k in f.files}
    assert str(doc["source"]) == scalar.LOCK
    with np.load(data.trial.inputs.PATH) as f:
        verify(doc, f["steps"], f["flips"], original)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
