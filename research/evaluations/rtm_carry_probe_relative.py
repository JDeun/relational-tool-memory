"""R1878. Choose fault protection without reading the disputed reply."""

import numpy as np
import rtm_carry_probe_shelter as earlier
import torch

PATH = earlier.PATH.with_name("rtm-autoresearch-1878-relative.npz")
LOCK = "ac6ccb278f71090cebf700be231275f671364764eab2e2d89d9e339de23696d5"
GATES = ("relative", "delivered", "updated", "opposite", "half", "absolute", "majority")
NAMES = earlier.NAMES + GATES
prev = earlier.score.prev


def relative(law):
    c, f = law[..., 1, :].sum(-1), law[..., 2, :].sum(-1)
    return np.divide(f, c + f, out=np.full_like(f, 0.5), where=(c + f) > 0)


def gates(a, b, m):
    z = np.broadcast_to(relative(m), a.shape[:-2])
    f = np.broadcast_to(m[..., 2, :].sum(-1), z.shape)
    return np.stack(
        [z, relative(a), relative(b), 1 - z, np.full_like(z, 0.5), f, z > 0.5], axis=1
    )


def prepare():
    assert prev.b.decoder.sha256_file(earlier.PATH) == LOCK
    with np.load(earlier.PATH, allow_pickle=False) as data:
        assert (
            tuple(data["names"]) == earlier.NAMES
            and str(data["source"]) == earlier.LOCK
        )
        values = data["p"]
        lag = data["lag"]
    _, idx, a, b, m = earlier.distributions()
    np.testing.assert_array_equal(idx, lag)
    rate = gates(a, b, m)
    np.testing.assert_array_equal(rate[0, 0], rate[1, 0])
    assert 0 <= rate.min() <= rate.max() <= 1 + 1e-12
    u = values[:, earlier.NAMES.index("update")]
    v = values[:, earlier.NAMES.index("mass")]
    np.testing.assert_allclose(u, b[..., 1].sum(-1), atol=1e-11, rtol=0)
    protected = earlier.protect(a, b, 2, "mass")
    np.testing.assert_allclose(v, protected[..., 1].sum(-1), atol=1e-11, rtol=0)
    p = u[:, None] + rate * (v - u)[:, None]
    joint = b + rate[:, 0, ..., None, None] * (protected - b)
    np.testing.assert_allclose(joint[..., 1].sum(-1), p[:, 0], atol=1e-11, rtol=0)
    np.testing.assert_allclose(p[:, 0] + p[:, 3], u + v, atol=1e-12, rtol=0)
    return {
        "source": np.array(LOCK),
        "names": np.array(NAMES),
        "lag": lag,
        "p": np.concatenate([values, p], axis=1),
        "rate": rate,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(prev.b.decoder.sha256_file(PATH), doc["rate"][:, 0].mean())
