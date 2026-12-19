"""R1994. Temporarily marginalize one received bit other than the verified location."""

import hashlib

import numpy as np
import rtm_carry_delivery_propagation as study
import torch

run = study.run
PATH = study.PATH.with_name("rtm-autoresearch-1994-withdrawal.npz")


def evidence(values, steps, p):
    prior = study.channels(run.priors()[-1])[0].reshape(-1, 256)
    count = 2 ** (steps[:, :, None] <= np.arange(64)).sum(1).ravel()
    offsets = count.cumsum() - count
    den = np.full_like(p.reshape(16, -1), np.nan)
    for k in np.unique(count):
        if k == 1:
            continue
        n = 2 * (int(k).bit_length() - 1)
        idx = offsets[count == k][None, :] + np.arange(k)[:, None]
        log, prob = values[:, idx]
        mass = np.exp(log - log.max(0))
        h = run.kernel(prior[:n], k).reshape(-1, k)
        d = h @ mass
        assert d.min() > 0
        den[:n, idx] = d.reshape(n, *idx.shape)
        np.testing.assert_allclose(
            ((h @ (mass * prob)) / d).reshape(n, *idx.shape),
            p.reshape(16, -1)[:n, idx],
            rtol=0,
            atol=2e-12,
        )
    return den.reshape(p.shape)


def forecasts(base, p, den, choices, i):
    rank, slot = choices[i, :, :1]
    joint = study.study.forecast(base, p, i, rank, slot)[0]
    ts = base["steps"][i]
    original = base["original"][i]
    received = original ^ run.IDS
    idx = run.indices(ts, base["offsets"][i], original)
    t = np.arange(64)
    when = ts[rank[0, received]]
    loc = slot[0, received]
    bit = run.MASKS[run.IDS, loc]
    out = np.broadcast_to(joint, (9, *joint.shape)).copy()
    for j, step in enumerate(ts):
        valid = (t >= step) & (t >= when[:, None]) & (loc[:, None] != j)
        u, v = np.nonzero(valid)
        a = idx[u, v]
        b = idx[u ^ (1 << j), v]
        assert (a != b).all()
        x = loc[u], bit[u]
        d1 = den[x[0], x[1], a]
        d2 = den[x[0], x[1], b]
        np.testing.assert_array_equal(joint[u, v], p[x[0], x[1], a])
        out[j + 1, u, v] = (d1 * p[x[0], x[1], a] + d2 * p[x[0], x[1], b]) / (d1 + d2)
        np.testing.assert_array_equal(out[j + 1][~valid], joint[~valid])
    assert 0 <= out.min() <= out.max() <= 1
    return out


def prepare():
    doc, base, p = study.study.verify()
    with np.load(study.study.tree.PATH, allow_pickle=False) as f:
        den = evidence(f["tree"], base["steps"], p)
    choices = doc["decisions"]
    digest = hashlib.sha256()
    for i in range(len(choices)):
        pred = forecasts(base, p, den, choices, i)
        digest.update(pred.astype("<f8", copy=False).tobytes())
    record = {
        "source": doc["forecasts"],
        "forecasts": np.array(digest.hexdigest()),
        "decisions": choices[:, :, 0],
    }
    return record, base, p, den, choices


def verify(doc):
    with np.load(PATH, allow_pickle=False) as f:
        assert set(f.files) == set(doc)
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
