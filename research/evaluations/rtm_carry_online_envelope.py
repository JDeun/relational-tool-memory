"""R2116–2117. Phase-only replay and a per-request envelope for recovery scores."""

import numpy as np
import rtm_carry_online_adapter_score as prior
import torch

model = prior.model
PATH = model.PATH.with_name("rtm-autoresearch-2117-envelope.npz")
BASE = "734f9d869a305fc647449e32820080986e7c9ce4285bc0169682d30940cb7d03"
NAMES = ("phase", "up", "down", "commonLow", "commonHigh", "freeLow", "freeHigh")


def extrema(mass, hit, p, steps):
    """Only cohorts whose first subsequent check has happened are eligible."""
    seen = steps[:, None, None, :] <= np.arange(64)[:, None]
    m, h = mass * seen, hit * seen
    total_m, total_h = m.sum(-1), h.sum(-1)
    lo, hi = np.expm1([-1.0, 1.0])
    low = (p + lo * total_h) / (1 + lo * total_m)
    high = (p + hi * total_h) / (1 + hi * total_m)
    rates = np.divide(h, m, out=np.zeros_like(m), where=m > 0)
    order = rates.argsort(axis=-1)
    mh = np.take_along_axis(m, order, axis=-1).cumsum(-1)
    hh = np.take_along_axis(h, order, axis=-1).cumsum(-1)

    # Prefix of smallest rates at high weight minimizes success for some cut.
    def cuts(a, b):
        return ((p + a * total_h)[..., None] + (b - a) * hh) / (
            (1 + a * total_m)[..., None] + (b - a) * mh
        )

    common_low = np.minimum(low, high)
    common_high = np.maximum(low, high)
    free_low = np.minimum(common_low, cuts(lo, hi).min(-1))
    free_high = np.maximum(common_high, cuts(hi, lo).max(-1))
    return np.stack([common_low, common_high, free_low, free_high])


def replay(mass, hit, p, steps, recovered):
    # At a check, use only the true phase of that same request.
    frozen = np.take_along_axis(recovered, steps, axis=1)
    count = (steps[:, :, None] <= np.arange(64)).sum(1)
    signal = np.take_along_axis(
        np.column_stack([np.zeros(len(p)), np.where(frozen, 1.0, -1.0)]), count, axis=1
    )
    seen = steps[:, None, None, :] <= np.arange(64)[:, None]
    m = (mass * seen).sum(-1)
    h = (hit * seen).sum(-1)
    z = np.stack([signal, np.sign(count), -np.sign(count)])[:, :, None, :]
    change = np.expm1(z)
    return (p + change * h) / (1 + change * m)


def prepare():
    pred, doc = prior.validate(BASE)
    with np.load(model.inputs.PATH) as f:
        args = tuple(f["test_" + k] for k in ("mass", "hit", "keep", "steps"))
    _, _, _, _, phase, _ = prior.score.prior.prev.source.direct.load()
    phase = phase.reshape(384, 64)
    np.testing.assert_array_equal(args[3], doc["steps"])
    q = replay(*args, np.isin(phase, [3, 4]))
    bounds = extrema(*args)
    assert np.all(q >= bounds[0] - 1e-12) and np.all(q <= bounds[1] + 1e-12)
    np.testing.assert_allclose(q[1:].min(0), bounds[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(q[1:].max(0), bounds[1], rtol=0, atol=1e-12)
    # All existing tilt policies use this bounded family except the exact tree.
    for a in pred[:-1]:
        assert np.all(a >= bounds[2] - 1e-11) and np.all(a <= bounds[3] + 1e-11)
    return {
        "source": np.array(prior.LOCK),
        "base": np.array(BASE),
        "names": np.array(NAMES),
        "forecast": np.concatenate([q, bounds]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
