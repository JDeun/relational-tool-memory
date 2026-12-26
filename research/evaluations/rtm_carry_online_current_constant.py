"""R2136–2137. Evaluate saturation, a fitted intercept and a cyclic score transplant."""

import numpy as np
import rtm_carry_online_current_score as previous
import torch

trial = previous.trial
model = trial.model
LOCK = "b0d08b6e10f1bc0e7015b2e31795204710bc5414bb308570a8209576069717a1"
PATH = trial.PATH.with_name("rtm-autoresearch-2137-constant.npz")
GRID = np.arange(-100, 101, dtype=float) / 100
NAMES = ("internal", "up", "fitted", "rotated")


def risk(s, m, h, p, on, y):
    d = np.expm1(np.where(on, s, 0.0))
    q = (p + d * h) / (1 + d * m)
    return float(((q - y[:, None]) ** 2).mean((0, 2)) @ model.inputs.old.data.WEIGHT)


def choose(loss):
    return min(range(len(GRID)), key=lambda i: (loss[i], abs(GRID[i]), GRID[i]))


def rotate(z, on):
    result = np.zeros_like(z)
    for j in range(0, len(z), 128):
        for t in range(64):
            keys = np.flatnonzero(on[j : j + 128, 0, t]) + j
            result[keys, :, t] = z[np.roll(keys, 1), :, t]
    return result


def prepare():
    train, test = trial.load()
    assert model.sha(trial.PATH) == LOCK
    y = trial.training_targets().numpy()
    args = [v.numpy() for v in train[1:]]
    loss = np.array([risk(k, *args, y) for k in GRID])
    best = GRID[choose(loss)]
    with np.load(trial.PATH) as f:
        z = np.tanh(f["scores"][:3])
        ref = f["forecast"][0]
    m, h, p, on = (v.numpy() for v in test[1:])
    w = model.inputs.old.data.WEIGHT[None, :, None] * on
    w = w / w.sum()
    influence = w * np.abs(h - m * p)
    influence /= influence.sum()
    stats = np.stack(
        [
            np.sum(item, axis=(1, 2, 3))
            for item in (w * z, w * (z < 0), w * (z >= 0.95), influence * (z >= 0.95))
        ],
        axis=-1,
    )
    perm = rotate(z[0], on)
    for j in range(0, len(z[0]), 128):
        ix = slice(j, j + 128)
        np.testing.assert_array_equal(
            np.sort(perm[ix], axis=0), np.sort(np.where(on[ix], z[0, ix], 0.0), axis=0)
        )
    d = np.expm1(
        np.where(
            on, np.stack([z[0], np.ones_like(p), np.full_like(p, best), perm]), 0.0
        )
    )
    q = (p + d * h) / (1 + d * m)
    np.testing.assert_allclose(q[0], ref, rtol=0, atol=1e-12)
    return {
        "forecast": q,
        "source": np.array(LOCK),
        "names": np.array(NAMES),
        "stats": stats,
        "loss": loss,
        "best": np.array(best),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare())
