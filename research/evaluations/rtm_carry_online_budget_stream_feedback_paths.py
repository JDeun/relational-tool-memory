"""R5387. Freeze moments of completed-check priors without loading success labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_stream_feedback as fb
import torch

REG = "1d3a86a35479f9fdd01274dbd8f47396f28f740f"
LOCK = "821978dd51d07b4b353b3c7138fcf21f49698484f22f94076bd8152f296caf79"
NAMES = (*fb.NAMES, "reverse")
DEST = fb.gate.f.ROOT / "rtm-autoresearch-5387-stream-feedback-paths.npz"


def moments(h, b, on, q, n):
    if (
        h.shape != b.shape
        or h.shape != on.shape
        or q.shape[1:] != h.shape
        or on.dtype != bool
        or not ((q >= 0) & (q <= 1)).all()
    ):
        raise ValueError("Unaligned actions")
    ix = (9 * h + b)[on]

    def reduce(a):
        return np.bincount(ix, a, minlength=n * 9).reshape(n, 9) / h.shape[-2]

    w = reduce(np.ones(len(ix)))
    first = np.stack([reduce(a[on]) for a in q])
    second = np.stack([reduce(a[on] ** 2) for a in q])
    assert (first <= w + 1e-12).all() and (first**2 <= w * second + 1e-12).all()
    return w, first, second


def audit(h, b, on, q, w, first, second):
    # Three fixed path functions unrelated to any actual outcome.
    ix = np.arange(w.size).reshape(w.shape)
    o = (ix % 23) / 22
    delta = (ix % 19) / 18 - o
    y = ix % 2
    exact = (o[h, b] + q * delta[h, b] - y[h, b]) ** 2 * on
    brute = exact.sum((-2, -1)) / h.shape[-2]
    estimate = (o - y) ** 2 * w + 2 * (o - y) * delta * first + delta**2 * second
    reconstructed = estimate.reshape(len(q), h.shape[0], -1).sum(-1)
    return float(abs(brute - reconstructed).max())


def compute(train, i):
    p, replies, past, h, b, _ = fb.sample(train, i)
    states = []
    losses = []
    error = 0.0
    for left in (True, False):
        pick = fb.select(p, left)
        y = fb.gather(replies, pick)
        v, q = fb.checked(fb.gather(p, pick), y)
        rotated = np.stack(
            [
                np.roll(q[0].reshape(2, 2, 4, 128, 16), j, axis=2).reshape(y.shape)
                for j in (1, 2, 3)
            ]
        )
        rates = np.concatenate([q, past[None], rotated, 1 - q[:1]])

        def combine(x):
            return np.concatenate([x[:7], x[7:10].mean(0, keepdims=True), x[10:]])

        loss = (v[0] + rates * (v[1] - v[0]) - y) ** 2
        losses.append(combine(loss[..., 1:].mean((-2, -1)))[:8])
        actions = np.stack([pick, ~pick], -1).reshape(replies.shape)
        schedules = []
        for t in range(2):
            prior = np.repeat(rates[:, t], 2, axis=-1)
            w, a, c = moments(h, b, actions[t], prior, 256)
            error = max(error, audit(h, b, actions[t], prior, w, a, c))
            schedules.append(np.concatenate([w[None], combine(a), combine(c)]))
        states.append(schedules)
    return np.mean(states, 0), np.mean(losses, 0).transpose(1, 2, 0), error


def report():
    f = fb.gate.f
    path = f.ROOT / "rtm-autoresearch-5386-stream-feedback.json"
    assert f.pred.sha(path) == LOCK and f.pred.sha(fb.info.DEST) == fb.PACK
    d = json.loads(path.read_text())
    out = {}
    for train, stage in ((True, "train"), (False, "test")):
        values, loss, checks = zip(*(compute(train, i) for i in range(4)), strict=True)
        z = np.stack(values)
        blocks = np.stack(loss).reshape(4, 2, 2, 4, 8).transpose(2, 0, 3, 1, 4)
        err = max(*checks, float(abs(blocks - d[stage]["blocks"]).max()))
        if not train:
            with np.load(fb.info.DEST) as a:
                err = max(err, float(abs(z[:, :, 0] - a["weights"][:, :, 2, 0]).max()))
        assert err < 1e-12, err
        w, a, c = z[:, :, 0], z[:, :, 1:10], z[:, :, 10:]
        np.testing.assert_array_equal(w.reshape(4, 2, 8, -1).sum(-1), 16)
        for k, x in enumerate([w, a, c]):
            out[stage + ("Weight", "First", "Second")[k]] = x
        deviation = c - a + w[:, :, None] / 4
        out[stage + "Deviation"] = (
            deviation.reshape(4, 2, 9, 2, -1).sum(-1).mean((0, 1)) / 64
        )
        out[stage + "Error"] = err
    return {
        "run": 5387,
        "registration": REG,
        "sources": [LOCK, fb.PACK],
        "methods": NAMES,
        **out,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    data = report()
    with args.output.open("xb") as out:
        np.savez_compressed(out, **data)
    print(fb.gate.f.pred.sha(args.output))
