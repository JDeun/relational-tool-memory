"""R1875. Preserve the delivered reply's joint contribution under inspection faults."""

import numpy as np
import rtm_carry_probe_reopen_score as score
import torch

PATH = score.study.PATH.with_name("rtm-autoresearch-1875-shelter.npz")
LOCK = "c43d3b70b26a90c21c4b1fcf5c11fd2966ae77aa91939d5c6963b2d68eb1c37b"
NAMES = (*score.study.NAMES, "joint", "mass", "conditional", "stable", "change")


def normalize(x, backup):
    s = x.sum(-1, keepdims=True)
    b = backup.sum(-1, keepdims=True)
    fallback = np.divide(backup, b, out=np.zeros_like(x), where=b > 0)
    return np.divide(x, s, out=fallback, where=s > 0)


def protect(a, b, k, mode):
    assert mode in ("mass", "conditional", "joint")
    rest = [j for j in range(3) if j != k]
    x, y = a[..., k, :], b[..., k, :]
    others = a[..., rest, :].reshape(*a.shape[:-2], 4)
    corrected = b[..., rest, :].reshape(*b.shape[:-2], 4)
    z = np.empty_like(a)
    if mode == "conditional":
        z[..., k, :] = normalize(x, y) * y.sum(-1, keepdims=True)
        z[..., rest, :] = b[..., rest, :]
    else:
        z[..., k, :] = (
            x if mode == "joint" else normalize(y, x) * x.sum(-1, keepdims=True)
        )
        z[..., rest, :] = (
            normalize(corrected, others) * others.sum(-1, keepdims=True)
        ).reshape(*a.shape[:-2], 2, 2)
    assert np.min(z) >= 0
    np.testing.assert_allclose(z.sum((-1, -2)), 1.0, rtol=0, atol=1e-11)
    return z


def distributions():
    p, u, lag = score.load(LOCK)
    p = p.reshape(2, 6, 384, 64)
    with np.load(score.study.source.study.fork.PATH, allow_pickle=False) as f:
        a, m = f["law"][[0, -1]]
    # Recover the other delivery for replay only. Each policy sees just one
    # response-conditioned branch plus the masked branch and its evidence ratio.
    other = (m - u[0, ..., None, None] * a) / u[1, ..., None, None]
    assert other.min() > -1e-11
    raw = np.stack([a, np.maximum(other, 0.0)])
    np.testing.assert_allclose(raw.sum((-1, -2)), 1.0, atol=1e-11, rtol=0)
    np.testing.assert_allclose(raw[..., 1].sum(-1), p[:, 3], atol=1e-11, rtol=0)
    corrected = raw + (0.1 / (0.1 + 0.8 * u))[..., None, None] * (m - raw)
    np.testing.assert_allclose(corrected[..., 1].sum(-1), p[:, 0], atol=1e-11, rtol=0)
    return p, lag, raw, corrected, m


def prepare():
    p, lag, raw, corrected, _ = distributions()
    out = []
    for k, mode in (
        (2, "joint"),
        (2, "mass"),
        (2, "conditional"),
        (0, "joint"),
        (1, "joint"),
    ):
        z = protect(raw, corrected, k, mode)
        if mode == "joint":
            np.testing.assert_array_equal(z[..., k, :], raw[..., k, :])
        out.append(np.clip(z[..., 1].sum(-1), 0.0, 1.0))
    values = np.concatenate((p, np.stack(out, axis=1)), axis=1)
    return {"source": np.array(LOCK), "names": np.array(NAMES), "p": values, "lag": lag}


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(score.prev.b.decoder.sha256_file(PATH))
