"""R2363–2364. Contrast cause probabilities conditional on the two possible originals."""

import numpy as np
import rtm_carry_online_current_alarm_value as value
import torch

fit, info = value.fit, value.info
SOURCE = "6fcadc87701d6f703abd93ac78b6d9d8f4644743b72404b24ba2d0340817c4d3"
PATH = info.PATH.with_name("rtm-autoresearch-2364-direction.npz")


def direction(a):
    assert a.shape[-2:] == (2, 4) and np.isfinite(a).all() and a.min() >= 0
    p = a.sum(-1, keepdims=True)
    np.testing.assert_allclose(p.sum(-2), 1, atol=1e-12, rtol=0)
    q = np.divide(a, p, out=np.zeros_like(a), where=p > 0)
    return np.sqrt(p.prod(-2)) * (q[..., 1, :] - q[..., 0, :])


def verify(a, v):
    d = direction(a)
    mass = a.sum(-1, keepdims=True)
    norm = np.sqrt(mass.prod(-2))
    # The numerator is P(E,C)-P(E)P(C), using both rows for stability near a boundary.
    cov = mass[..., 0, :] * a[..., 1, :] - mass[..., 1, :] * a[..., 0, :]
    other = np.divide(cov, norm, out=np.zeros_like(cov), where=norm > 0)
    checks = np.array(
        [
            abs(d.sum(-1)).max(),
            abs(d * d - v).max(),
            abs(d + direction(a[..., ::-1, :])).max(),
            abs(d - other).max(),
        ]
    )
    assert checks.max() < 1e-12 and abs(d).sum(-1).max() <= 1 + 1e-12
    return d, checks


def prepare():
    value.load(SOURCE)
    result = {"source": np.array(SOURCE)}
    with np.load(info.PATH) as f:
        for k in ("", "test_"):
            d, checks = verify(f[k + "joint"], f[k + "value"])
            result[k + "direction"] = d
            result[k + "checks"] = checks
    return result


def load(lock):
    assert fit.model.sha(PATH) == lock
    data = prepare()
    with np.load(PATH) as f:
        assert set(f.files) == set(data)
        for k, a in data.items():
            np.testing.assert_array_equal(f[k], a)
    return tuple(torch.from_numpy(data[k + "direction"]) for k in ("", "test_"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = prepare()
    fit.model.save(PATH, out)
    for k in ("", "test_"):
        d = out[k + "direction"]
        print(d.shape, out[k + "checks"], abs(d).sum(-1).max())
