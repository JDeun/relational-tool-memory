"""R2133–2134. Tilt the original rule wherever it is still predictive."""

import sys

import numpy as np
import rtm_carry_online_current_states as states
import torch

model = states.model
trial = states.trial
PATH = trial.PATH.with_name("rtm-autoresearch-2134-valid.npz")
NAMES = (*trial.FIT, "up", "down", "belief", "oracle")


def tilt(s, m, h, p):
    d = np.expm1(s)
    return (p + d * h) / (1 + d * m)


def forecasts(m, h, p, on, s):
    # All non-change states predict with the original rule.
    mass = m[..., [0, 2, 3]].sum(-1)
    hit = h[..., [0, 2, 3]].sum(-1)
    belief = 1 - 2 * m[..., 1]
    constant = np.ones_like(p)
    logits = np.stack([*np.tanh(s), constant, -constant, belief])
    return tilt(np.where(on, logits, 0.0), mass, hit, p)


def diagnostic(m, h, p, change):
    return tilt(np.where(change, -1.0, 1.0), 1 - m[..., 1], p - h[..., 1], p)


def prepare(lock, source):
    assert model.sha(states.PATH) == lock and model.sha(trial.PATH) == source
    with np.load(states.PATH) as f:
        np.testing.assert_array_equal(f["source"], [trial.TRAIN, trial.inputs.HELD])
        data = f["held"]
    with np.load(states.trace.PATH) as f, np.load(model.inputs.PATH) as g:
        p, t = g["test_keep"], g["test_steps"]
        states.validate(data, f["values"], p, t, g["test_flips"])
        flips = g["test_flips"]
    on = np.arange(64) >= t[:, None, :1]
    with np.load(trial.PATH) as f:
        assert str(f["source"]) == trial.LOCK
        s = f["scores"][:3]
    args = data[..., 0], data[..., 1], p
    q = forecasts(*args, on, s)
    assert np.isfinite(q).all() and q.min() >= -1e-12 and q.max() <= 1 + 1e-12
    assert ((q - p) * ~on == 0.0).all()
    assert states.prefix.audit(np.moveaxis(q, 0, -1), t, flips)[1] < 1e-10
    # Compute the inaccessible diagnostic separately after forming every usable forecast.
    phase = states.prefix.previous.score.prior.prev.source.direct.load()[4]
    oracle = diagnostic(*args, phase.reshape(384, 1, 64) == 1)
    assert oracle.min() >= -1e-12 and oracle.max() <= 1 + 1e-12
    return {
        "source": np.array([lock, source]),
        "names": np.array(NAMES),
        "forecast": np.stack([*q, oracle]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(*sys.argv[1:]))
