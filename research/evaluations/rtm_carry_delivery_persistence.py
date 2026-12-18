"""R1991. Infer persistence from the received prefix and at most one verified response."""

import hashlib

import numpy as np
import rtm_carry_delivery_channel as channel
import torch

study = channel.study
run = study.run
PATH = channel.PATH.with_name("rtm-autoresearch-1991-persistence.npz")
LOCK = "881526afe372b054cc3f9bda4568b7e5095c7311e428ad4dda0873c7d77e5c0e"


def posterior(values, steps):
    priors = run.priors()[[3, 4]]
    conditional = priors[None, None, :, :] * (
        run.MASKS.T[:, None, None, :] == np.arange(2)[None, :, None, None]
    )
    kernels = np.concatenate([priors, conditional.reshape(-1, 256)])
    count = 2 ** (steps[:, :, None] <= np.arange(64)).sum(1).ravel()
    starts = count.cumsum() - count
    assert values.shape == (2, count.sum())
    prob = np.full((17, count.sum()), np.nan)
    for k in np.unique(count):
        j = int(k).bit_length() - 1
        idx = starts[count == k][None, :] + np.arange(k)[:, None]
        log = values[0, idx]
        mass = np.exp(log - log.max(axis=0))
        h = run.kernel(kernels[: 2 + 4 * j], k).reshape(-1, k)
        evidence = (h @ mass).reshape(1 + 2 * j, 2, *idx.shape)
        assert evidence.min() > 0
        if j:
            recovered = evidence[1:].reshape(j, 2, 2, *idx.shape).sum(1)
            np.testing.assert_allclose(
                recovered,
                np.broadcast_to(evidence[0], recovered.shape),
                rtol=2e-12,
                atol=1e-14,
            )
        p = evidence[:, 1] / evidence.sum(axis=1)
        if j <= 1:
            np.testing.assert_allclose(p, 0.5, rtol=0, atol=2e-14)
        p[np.abs(p - 0.5) < 1e-14] = 0.5
        prob[: len(p), idx] = p
    return prob


def forecast(base, p, mid, choices, prob, i):
    a, flags = study.forecasts(base, p, mid, i, choices)
    joint, middle = a[:2]
    steps = base["steps"][i]
    original = base["original"][i]
    rank, slot = choices[i, :, 0]
    received = run.IDS ^ original
    when = steps[rank[received]]
    loc = slot[received]
    assert np.all(loc <= rank[received])
    idx = run.indices(steps, base["offsets"][i], original)
    active = np.arange(64) >= when[:, None]
    row = np.where(active, 1 + 2 * loc[:, None] + flags[:, None], 0)
    z = prob[row, idx]
    assert 0 <= z.min() <= z.max() <= 1
    np.testing.assert_array_equal(joint[~active], middle[~active])
    hard = np.where(z > 0.5, joint, middle)
    soft = z * joint + (1 - z) * middle
    soft[~active] = joint[~active]
    return np.stack([joint, middle, hard, soft]), z, active, prob[0, idx]


def prepare():
    assert study.study.tree.sha(channel.PATH) == LOCK
    ref, base, p, _, mid, choices = channel.prepare()
    channel.verify(ref)
    with np.load(study.study.tree.PATH, allow_pickle=False) as f:
        prob = posterior(f["tree"], base["steps"])
    digest = hashlib.sha256()
    for i in range(len(choices)):
        for v in forecast(base, p, mid, choices, prob, i):
            digest.update(v.astype("<f8", copy=False).tobytes())
    record = {
        "source": np.array(LOCK),
        "forecasts": np.array(digest.hexdigest()),
        "decisions": choices[:, :, 0],
    }
    return record, base, p, mid, choices, prob


def verify(doc):
    with np.load(PATH, allow_pickle=False) as f:
        assert set(doc) == set(f.files)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc, *_ = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    verify(doc)
    print(study.study.tree.sha(PATH), doc["forecasts"])
