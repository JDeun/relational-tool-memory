"""R2122–2123. Apply past check scores to the whole returning population."""

import numpy as np
import rtm_carry_online_bias as bias
import rtm_carry_online_delay as trace
import torch

model = bias.model
PATH = trace.PATH.with_name("rtm-autoresearch-2123-broadcast.npz")
SOURCES = {
    "delay": (
        trace.PATH,
        "c51404599615e8b2091922e5c451280b176cd4b7b122b045713f11f723454057",
    ),
    "small": (model.PATH, bias.BASE),
    "large": (
        bias.scale.transfer.PATH,
        "15f5748d93b464d08a5a40b8ae2722412428079d0b8d8ecfec1ec308d4d793eb",
    ),
    "ordinal": (
        bias.FROZEN,
        "1d666e7a1d9d6f029101570289f4d2e50717d5bda9828b3d799cdd2713364fae",
    ),
    "inputs": (trace.timeline.PATH, bias.LOCK),
}
ARMS = ("small", "small4", "large", "large4", "mlp", "ordinal")
NAMES = (
    "up",
    "down",
    "off",
    "old",
    "base",
    "exact",
    *ARMS,
    *(k + "_last" for k in ARMS),
)


def weights(s, steps, last=False):
    counts = (steps[:, :, None] <= np.arange(64)).sum(1)
    raw = s if last else s.cumsum(-1)
    padded = np.pad(raw, ((0, 0), (0, 0), (1, 0)))
    return np.tanh(np.take_along_axis(padded, counts[:, None, :], axis=-1))


def project(log_weight, mass, hit, p):
    change = np.expm1(log_weight)
    return (p + change * hit) / (1 + change * mass)


def prepare():
    for path, lock in SOURCES.values():
        assert model.sha(path) == lock, path
    with np.load(trace.PATH) as f:
        values = f["values"]
    trace.validate(values)
    with np.load(trace.timeline.PATH) as f:
        p, steps = f["test_keep"], f["test_steps"]
    with np.load(model.PATH) as f:
        orig = f["forecast"]
        a, b = f["scores"][[0, model.NAMES.index("mlp")]]
    with np.load(bias.scale.transfer.PATH) as f:
        c = f["scores"][0]
    with np.load(bias.FROZEN) as f:
        avg = np.broadcast_to(f["means"], a.shape)
    args = values[..., 0], values[..., 1], p
    q = [project(z, *args) for z in (1.0, -1.0, 0.0)]
    np.testing.assert_allclose(
        q[2], orig[model.NAMES.index("relationOff")], rtol=0, atol=1e-10
    )
    q.extend(orig[model.NAMES.index(k)] for k in ("internal", "mlp", "exact"))
    for last in (False, True):
        for s in (a, 4 * a, c, 4 * c, b, avg):
            z = weights(s, steps, last)
            out = project(z, *args)
            mask = np.arange(64) < steps[:, None, :1]
            assert (z * mask == 0).all() and ((out - p) * mask == 0).all()
            q.append(out)
    q = np.stack(q)
    assert q.shape == (len(NAMES), 384, 9, 64) and np.isfinite(q).all()
    assert q.min() >= -1e-12 and q.max() <= 1 + 1e-12
    return {
        "names": np.array(NAMES),
        "forecast": q,
        "source": np.array([k for _, k in SOURCES.values()]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
