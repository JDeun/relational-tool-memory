"""R1989. Update channel weights after verification without conditioning other bits within each channel."""

import hashlib

import numpy as np
import rtm_carry_delivery_propagation_score as prev
import torch

study = prev.study
run = study.run
PATH = study.PATH.with_name("rtm-autoresearch-1989-channel.npz")


def intermediate():
    prior = run.priors()[[0, 3, 4]]
    weight = np.array([0.5, 0.25, 0.25])
    np.testing.assert_allclose(weight @ prior, run.priors()[-1], rtol=0, atol=2e-16)
    error = prior @ run.MASKS
    likelihood = np.stack([1 - error, error], axis=2)
    weights = weight[:, None, None] * likelihood
    weights /= weights.sum(axis=0)
    expected = np.array([[5 / 9, 0], [2 / 9, 0.5], [2 / 9, 0.5]])
    np.testing.assert_allclose(
        weights, np.broadcast_to(expected[:, None], weights.shape), rtol=0, atol=1e-14
    )
    other = run.IDS[None, :] ^ (2 ** np.arange(8)[:, None])
    marginal = prior[:, None, :] + prior[:, other]
    ok = run.MASKS.T[:, None, :] == np.arange(2)[None, :, None]
    q = np.einsum("akb,aki->kbi", weights, marginal) * ok
    np.testing.assert_allclose(q.sum(-1), 1, rtol=0, atol=1e-14)
    expected = np.broadcast_to(
        np.array([4 / 45, 1 / 5])[None, :, None], (8, 2, 8)
    ).copy()
    for k in range(8):
        expected[k, :, k] = [0, 1]
    np.testing.assert_allclose(q @ run.MASKS, expected, rtol=0, atol=1e-14)
    return q


def prepare():
    assert study.study.tree.sha(study.PATH) == prev.LOCK
    ref, base, p, solo, choices = study.verify()
    with np.load(study.study.tree.PATH, allow_pickle=False) as f:
        values = f["tree"]
    q = intermediate()
    mid = run.integrate(values, base["steps"], q.reshape(-1, 256)).reshape(p.shape)
    digest = hashlib.sha256()
    for i in range(len(choices)):
        pred, _ = study.forecasts(base, p, mid, i, choices)
        digest.update(pred[1].astype("<f8", copy=False).tobytes())
    return (
        {
            "previous": ref["forecasts"],
            "prior": q,
            "forecasts": np.array(digest.hexdigest()),
        },
        base,
        p,
        solo,
        mid,
        choices,
    )


def verify(record):
    with np.load(PATH, allow_pickle=False) as f:
        assert set(record) == set(f.files)
        for k, v in record.items():
            np.testing.assert_array_equal(f[k], v)


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc, *_ = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    verify(doc)
    print(study.study.tree.sha(PATH), doc["forecasts"])
