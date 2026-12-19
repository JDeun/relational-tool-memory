"""R3213–3216. Integrate out random partners, keeping the history as sampling unit."""

import numpy as np
import rtm_carry_online_current_second_loss as data

trial = data.trial
W = trial.pair.W
NAMES = trial.NAMES
SIZE = 32
I, J = np.triu_indices(SIZE, 1)
TARGET = NAMES.index("internal")
BASE = NAMES.index("error")


def pseudo(incident):
    # incident[i] is the mean of the n-1 pair observations incident on i.
    n = incident.shape[-1]
    mean = incident.mean(-1, keepdims=True)
    return (2 * (n - 1) * incident - n * mean) / (n - 2)


def group(scores, gain):
    assert scores.shape[1:] == (32, 9) and gain.shape == (32, 9, 64)
    left = scores[:, I, :, None]
    right = scores[:, J, None, :]
    win = (left > right).astype(float) + 0.5 * (left == right)
    return integrate(scores, gain, win)


def integrate(scores, gain, win):
    assert win.shape == (len(scores), len(I), 9, 9)
    # Assign selection probabilities separately for every history and path.
    a = win @ W
    b = (1 - win).swapaxes(-1, -2) @ W
    np.testing.assert_allclose(a @ W + b @ W, 1, rtol=0, atol=1e-14)
    prob = np.zeros_like(scores, dtype=float)
    for k in range(len(scores)):
        np.add.at(prob[k], I, a[k])
        np.add.at(prob[k], J, b[k])
    prob /= 31
    g = np.einsum("khp,hpr,p->khr", prob, gain, W)
    avg = gain.mean(-1)
    values = 0.5 * ((a * avg[I]) @ W + (b * avg[J]) @ W)
    np.testing.assert_allclose(g.mean((1, 2)), values.mean(-1), rtol=0, atol=1e-15)
    incidents = np.zeros((len(scores), 32))
    for k, row in enumerate(values):
        incidents[k] = np.bincount(I, row, minlength=32) + np.bincount(
            J, row, minlength=32
        )
    jack = pseudo(incidents / 31)
    np.testing.assert_allclose(jack.mean(-1), values.mean(-1), atol=1e-15, rtol=0)
    # Conditional gain if, for the actual error paths, allocation switches sides.
    w = W[:, None] * W[None, :]
    changed = win[TARGET] - win[BASE]
    effect = 0.5 * changed * (avg[I, :, None] - avg[J, None, :])
    parts = np.array(
        [
            (w * abs(changed)).sum() / len(I),
            (w * effect.clip(min=0)).sum() / len(I),
            (w * effect.clip(max=0)).sum() / len(I),
        ]
    )
    assert abs(parts[1:].sum() - (values[TARGET] - values[BASE]).mean()) < 1e-15
    return g, jack, parts, prob


def evaluate(scores, gain):
    out = []
    for i in range(0, 256, 32):
        out.append(group(scores[:, i : i + 32], gain[i : i + 32]))
    g, jack, parts, prob = zip(*out, strict=True)
    return (
        np.concatenate(g, 1),
        np.concatenate(jack, 1),
        np.stack(parts),
        np.concatenate(prob, 1),
    )


def load(lock):
    assert data.model.sha(data.PATH) == lock
    with np.load(data.PATH) as doc:
        assert str(doc["source"]) == data.SCORES
        np.testing.assert_array_equal(doc["trials"], trial.study.data.RUNS)
        return (
            doc["score"],
            doc["gain"],
            dict(zip(data.PHASES, np.moveaxis(doc["masks"], 1, 0), strict=True)),
        )
