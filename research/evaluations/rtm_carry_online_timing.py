"""R2120. Contrast timing and scope of privileged evidence on development data."""

import sys

import numpy as np
import rtm_carry_online_delay as trace
import torch

trial = trace.trial
model = trial.model
PATH = trace.PATH.with_name("rtm-autoresearch-2120-delay.npz")


def compare(m, h, p, steps, mass, hit, state):
    t = np.arange(64)
    seen = steps[:, None, None, :] <= t[:, None]
    latest = (seen[:, 0] & np.take_along_axis(state, steps, axis=1)[:, None, :]).any(-1)
    assert not (np.diff(state.astype(int)) < 0).any()
    lag = state & ~latest
    a = trial.replay(m, h, p, steps, state)[0]
    change = np.expm1(np.where(state, 1.0, -1.0))[:, None]
    b = (p + change * (h * seen).sum(-1)) / (1 + change * (m * seen).sum(-1))
    c = (p + change * hit) / (1 + change * mass)
    z = np.where(state[:, None], mass, 1 - mass)
    d = np.divide(
        np.where(state[:, None], hit, p - hit), z, out=p.copy(), where=z > 1e-12
    )
    np.testing.assert_allclose((a - b) * ~lag[:, None], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        (b - c) * (steps[:, :, None] == t).any(1)[:, None], 0, rtol=0, atol=1e-12
    )
    values = np.stack([a, b, c, d])
    assert (
        np.isfinite(values).all() and values.min() >= -1e-9 and values.max() <= 1 + 1e-9
    )
    return values, lag, z <= 1e-12


def prepare(lock):
    assert model.sha(trace.PATH) == lock
    with np.load(trace.PATH) as f:
        assert str(f["source"]) == model.sha(trace.timeline.PATH)
        values = f["values"]
    trace.validate(values)
    with np.load(trace.timeline.PATH) as f:
        args = [f["test_" + k] for k in ("mass", "hit", "keep", "steps")]
    phase = trial.prior.score.prior.prev.source.direct.load()[4].reshape(384, 64)
    q, lag, back = compare(
        *args, values[..., 0], values[..., 1], np.isin(phase, [3, 4])
    )
    with np.load(trial.PATH) as f:
        np.testing.assert_array_equal(q[0], f["forecast"][0])
    return {"source": np.array(lock), "forecast": q, "lag": lag, "fallback": back}


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
