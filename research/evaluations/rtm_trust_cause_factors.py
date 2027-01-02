"""R1679. Replace three conditional probabilities separately, without labels."""

import numpy as np
import rtm_trust_cause_schedules as archive
import torch

seal = archive.seal
PATH = seal.root / "rtm-autoresearch-1679-factors.npz"
LOCK = "599da4f7ac6637cc7b96745c5b098452acfc7bb5f0450e8b894e8848419c64fa"
NAMES = ("off", "A", "C", "AC", "R", "AR", "CR", "ACR")


def ratio(p, q):
    return np.divide(p, q, out=np.full_like(p, 0.5), where=q > 0)


def factors(z):
    normal, change, fault, returned = np.moveaxis(z.sum(-1), -1, 0)
    return (
        change + fault,
        ratio(change, change + fault),
        ratio(returned, normal + returned),
    )


def combine(a, c, r):
    return np.stack(((1 - a) * (1 - r), a * c, a * (1 - c), (1 - a) * r), -1)


def variants(base, z):
    np.testing.assert_array_equal(base.sum(-1) > 0, z.sum(-1) > 0)
    x, y = factors(base), factors(z)
    cond = ratio(base[..., 1], base.sum(-1))
    np.testing.assert_allclose(cond, ratio(z[..., 1], z.sum(-1)), atol=1e-10, rtol=0)
    out = []
    for i in range(8):
        v = combine(*(y[j] if i & (1 << j) else x[j] for j in range(3)))
        np.testing.assert_allclose(v.sum(-1), 1, atol=1e-10, rtol=0)
        out.append((v * cond).sum(-1))
    for i, ref in ((0, base), (7, z)):
        np.testing.assert_allclose(out[i], ref[..., 1].sum(-1), atol=1e-10, rtol=0)
    return np.stack(out)


def prepare():
    assert seal.sha(archive.PATH) == LOCK
    with np.load(archive.PATH, allow_pickle=False) as f:
        assert tuple(f["schedules"]) == archive.MODES
        joint = dict(zip(f["names"].tolist(), f["joint"], strict=True))
        cuts = f["cuts"]
    off = joint.pop("off")
    same = np.arange(64) < cuts[..., None]
    probs = []
    for z in joint.values():
        archive.verify(z, off, cuts)
        p = variants(off, z)
        np.testing.assert_allclose(
            p[:, :, ::2][:, same], p[:, :, 1::2][:, same], rtol=0, atol=1e-9
        )
        probs.append(p)
    allp = np.stack(probs)
    assert (
        allp.shape == (12, 8, 2, 128, 64) and 0 <= allp.min() <= allp.max() <= 1 + 1e-12
    )
    return {
        "names": np.array(list(joint)),
        "masks": np.array(NAMES),
        "p": allp,
        "source": np.array(LOCK),
        "cuts": cuts,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        assert set(f.files) == set(doc)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(seal.sha(PATH))
