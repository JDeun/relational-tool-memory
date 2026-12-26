"""R5386. Does the previous paid check predict a future one?"""

import json

import numpy as np
import rtm_carry_online_budget_stream_information as info
import rtm_carry_online_budget_stream_refit as refit
import torch

from research.runtime.rtm_checked_duration import checked, gather, select

REG = "e5d12706af0486f9f4c09c284c7f90cd6b1db5ce"
PACK = "ecb6c06087f4738d64e4b1fbecee864f960a27489278186a67e252aa821a9ab0"
gate = info.gate
pairs = gate.pairs
stream = pairs.stream
prior = gate.prior
NAMES = (
    "reply",
    "reset",
    "persistent",
    "last",
    "long",
    "short",
    "observation",
    "rotated",
)
TRAIN_LOGS = (
    "748cd4ba4745a3af934b56c08f5ea920e1042e837e2db720c9310b8e909ae1b5",
    "f0a944cacfe062391d09381e362170fbc4afcf67675a5e0a8a5704f0667701c0",
    "8af072c0fa732b2a9bb55010bd98c7a4eabd1dc9928a35a57b1f422cefa85730",
    "6ead001bcdabd42d02e0ffa1cd9fdaf9441dd2b624def2ad2e941b4e773f3a49",
)


def verify(p, y, weights):
    like = np.where(y == 1, p, 1 - p)
    a, b = like
    x = np.full_like(a, 0.5)
    for i in range(1, a.shape[-1]):
        u = x[..., i - 1] * b[..., i - 1]
        v = (1 - x[..., i - 1]) * a[..., i - 1]
        x[..., i] = 0.9 * (u / (u + v)) + 0.05
    odds = np.ones_like(a, dtype=np.longdouble)
    odds[..., 1:] = np.cumprod(b[..., :-1].astype(np.longdouble) / a[..., :-1], axis=-1)
    err = max(
        float(abs(x - weights[0]).max()),
        float(abs(odds / (1 + odds) - weights[2]).max()),
    )
    assert err < 1e-10, err
    for cut in range(y.shape[-1]):
        changed = y.copy()
        changed[..., cut:] = 1 - y[..., cut:]
        _, w = checked(p, changed)
        np.testing.assert_array_equal(weights[..., : cut + 1], w[..., : cut + 1])
    return err


def score(values, replies, observation, left):
    pick = select(values, left)
    y = gather(replies, pick)
    v = gather(values, pick)
    p, w = checked(v, y)
    err = verify(p, y, w)
    mask = np.stack([pick, ~pick], -1).reshape(replies.shape)
    alt = gather(np.where(mask, replies, 1 - replies), pick)
    np.testing.assert_array_equal(y, alt)
    np.testing.assert_array_equal(w, checked(v, alt)[1])

    def loss(q):
        return (p[0] + q * (p[1] - p[0]) - y) ** 2

    # Move beliefs among four tool families within each environment.
    rotated = np.stack(
        [
            np.roll(w[0].reshape(2, 2, 4, 128, 16), j, axis=2).reshape(y.shape)
            for j in (1, 2, 3)
        ]
    )
    losses = np.concatenate(
        [loss(w), loss(observation)[None], loss(rotated).mean(0, keepdims=True)]
    )
    assert np.isfinite(losses).all() and (w[:4, ..., 0] == 0.5).all()
    return losses[..., 1:].mean((-2, -1)), w[0, ..., 1:].mean((-2, -1)), err, mask


def sample(train, i):
    r = (5332 if train else 5336) + i
    pred = refit.weights.pred if train else info.request.pred
    source = refit.weights.path(i) if train else info.request.path(i)
    lock = refit.LOCKS[i] if train else info.allocation.FILES[i]
    assert pred.sha(source) == lock
    path = pred.inputs.path(i)
    inputs = pred.sha(path)
    with np.load(source) as z:
        assert str(z["scores"]) == pred.sha(pred.output(i))
        values = z["probabilities" if train else "probability"]
    with np.load(pred.output(i)) as z:
        assert str(z["input"]) == inputs
    with np.load(path) as d:
        reply = (d["flips"] >> 5) & 1
        assert (d["steps"][:, 5] + 2 <= 63).all()
    order, b = stream.paths(r * 100 + 1)
    h = order + np.arange(8)[:, None, None] * 32
    p = values[:, :, h, b]
    assert p.shape == (2, 2, 8, 128, 32)
    y = np.broadcast_to(reply[h, b], p.shape[1:])
    logs = info.request.evidence.path(r)
    assert pred.sha(logs) == (TRAIN_LOGS if train else info.request.LOGS)[i]
    with np.load(logs) as z:
        ratio = z["logRatio"][0, ..., 63][:, h, b]
    observed = stream.replay(ratio)[0][0, ..., ::2]
    assert observed.shape == (2, 8, 128, 16)
    return p, y, observed, h, b, inputs


def phase(train, expected):
    losses, priors, files = [], [], []
    error = 0.0
    ties = 0
    for i in range(4):
        values, y, past, h, b, src = sample(train, i)
        files.append(src)
        a, s, e1, left = score(values, y, past, True)
        bscore, r0, e2, right = score(values, y, past, False)
        weight = (left.astype(float) + right) / 2
        np.testing.assert_array_equal(
            weight, pairs.allocation(abs(values[0] - values[1]))
        )
        assert (weight.reshape(2, 8, 128, 16, 2).sum(-1) == 1).all()
        if not train:
            for t in range(2):
                compressed = gate.compress(h, b, weight[t], np.zeros((3, *b.shape)))[0]
                np.testing.assert_array_equal(compressed, expected[i, t])
        ties += int((left[..., ::2] != right[..., ::2]).sum())
        losses.append(((a + bscore) / 2).transpose(1, 2, 0))
        priors.append((s + r0) / 2)
        error = max(error, e1, e2)
    blocks = np.stack(losses).reshape(4, 2, 2, 4, len(NAMES)).transpose(2, 0, 3, 1, 4)
    avg, se, ok, c = prior.simultaneous(blocks[..., 1:] - blocks[..., :1])
    assert avg.size == 28
    results = {}
    for e, env in enumerate(gate.risk.ENVS):
        for t, name in enumerate(gate.f.SCHEDULES):
            row = {}
            for m, n in enumerate(NAMES[1:]):
                v = avg[e, t, m]
                half = c * se[e, t, m]
                row[n] = (
                    [float(v), float(v - half), float(v + half)]
                    if ok[e, t, m]
                    else [float(v), None, None]
                )
            results[env + "/" + name] = row
    return {
        "inputs": files,
        "ties": ties,
        "error": error,
        "blocks": blocks.tolist(),
        "results": results,
        "meanPrior": np.stack(priors).reshape(4, 2, 2, 4).mean((0, 3)).T.tolist(),
        "critical": c,
        "wins": int((ok & (avg > c * se)).sum()),
        "pass": bool((ok & (avg > c * se)).all()),
    }


def report():
    assert gate.f.pred.sha(info.DEST) == PACK
    with np.load(info.DEST) as z:
        assert str(z["methods"][2]) == "disagreement"
        expected = z["weights"][:, :, 2, 0]
    return {
        "run": 5386,
        "registration": REG,
        "methods": NAMES,
        "exploratory": True,
        "repeats": stream.REPEATS,
        "draws": prior.partial.DRAWS,
        "seeds": prior.partial.SEEDS,
        "sources": [
            PACK,
            *refit.LOCKS,
            *info.allocation.FILES,
            *TRAIN_LOGS,
            *info.request.LOGS,
        ],
        "train": phase(True, None),
        "test": phase(False, expected),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
