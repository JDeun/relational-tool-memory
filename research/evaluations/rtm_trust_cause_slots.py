"""R1783. Retain the last seven corrected interventions in chronological slots."""

import numpy as np
import rtm_trust_cause_consecutive_fit as old
import torch

fit, reader = old.fit, old.reader
LINK = "943263059652dc4ebc237cae556594e24a9d792c74fc16dd40b41ddb1b78c16a"
PATH = reader.root / "rtm-autoresearch-1783-slots.npz"


def collect(check, z):
    # Only receipts strictly before the latest one have been corrected.
    n, t = check.shape
    assert z.shape == (3, n, t, 4, 2) and (check.sum(1) <= 8).all()
    latest = np.maximum.accumulate(np.where(check, np.arange(t), -1), axis=1)
    rows = np.arange(n)[:, None]
    positions = np.full((n, t, 7), -1, dtype=int)
    recent = latest
    for i in range(7):
        recent = np.where(recent > 0, latest[rows, (recent - 1).clip(min=0)], -1)
        positions[..., i] = recent
    past = (z[0] - z[2])[rows[..., None], positions.clip(min=0)]
    past[positions < 0] = 0
    return positions, past


def validate(d, positions, past):
    check, index, _, _, z = d
    count = (positions >= 0).sum(-1)
    np.testing.assert_array_equal(count, index.clip(min=0))
    n, t = check.shape
    for i in range(n):
        history = []
        for j in range(t):
            if check[i, j]:
                history.append(j)
            seen = history[:-1][::-1]
            assert positions[i, j].tolist() == seen + [-1] * (7 - len(seen))
            for k, u in enumerate(seen):
                assert np.array_equal(past[i, j, k], z[0, i, u] - z[2, i, u])
    assert not past[positions < 0].any()
    for cut in (1, 16, 32, 48, 63):
        flags = check.copy()
        flags[:, cut:] = False
        modified = z.copy()
        modified[:2, :, cut:] = z[1::-1, :, cut:]
        a, b = collect(flags, modified)
        np.testing.assert_array_equal(a[:, :cut], positions[:, :cut])
        np.testing.assert_array_equal(b[:, :cut], past[:, :cut])
    for k in range(8):
        modified = z.copy()
        mask = index == k
        modified[:2, mask] = z[1::-1, mask]
        _, b = collect(check, modified)
        np.testing.assert_array_equal(b[index <= k], past[index <= k])
    return count


def bundle(d, x, positions, past):
    n, t = d[0].shape
    counts = (positions >= 0).sum(-1)
    a = torch.from_numpy(past.reshape(1, n * t, 56)).expand(2, -1, -1)
    c = torch.from_numpy(counts.reshape(1, n * t, 1)).expand(2, -1, -1).to(x)
    assert torch.equal(a[..., :8], x[..., 8:16])
    return torch.cat([x[..., :8], a, x[..., 16:24], c], -1)


def prepare():
    assert reader.sha(old.PATH) == LINK
    train, held, x, rows = old.inputs()
    doc = {"source": np.array(old.LOCK), "prior": np.array(LINK)}
    for label, d, v in (("train", train, x), ("held", held, rows)):
        pos, past = collect(d[0], d[4])
        count = validate(d, pos, past)
        bundle(d, v, pos, past)
        print(label, np.bincount(count.ravel()).tolist(), flush=True)
        doc[label + "Positions"] = pos
        doc[label + "Past"] = past
    return doc


def inputs():
    train, held, x, rows = old.inputs()
    tensors = []
    with np.load(PATH, allow_pickle=False) as f:
        assert str(f["source"]) == old.LOCK and str(f["prior"]) == LINK
        for label, d, v in (("train", train, x), ("held", held, rows)):
            a, b = collect(d[0], d[4])
            np.testing.assert_array_equal(a, f[label + "Positions"])
            np.testing.assert_array_equal(b, f[label + "Past"])
            tensors.append(bundle(d, v, a, b))
    return train, held, *tensors


if __name__ == "__main__":
    torch.set_num_threads(1)
    old.data.fit.data.train.pairs.base.save(prepare(), PATH)
