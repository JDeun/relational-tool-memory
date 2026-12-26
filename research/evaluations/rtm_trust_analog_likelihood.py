"""R1849. Calibrate the two inspection likelihoods within each cause and outcome."""

import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_trust_analog_supervise as aux
import torch

mem, tilt = aux.mem, aux.tilt
PATH = mem.data.root / "rtm-autoresearch-1849-likelihood.npz"
TIMES = mem.data.root / "rtm-autoresearch-1849-times.json"
original_inputs = aux.learn.inputs


def from_reply(a, m, q):
    # The opposite mass is determined by the masked distribution.
    d = ((a - m) / (1 - q[..., None])).round(10).reshape(-1, 8)
    pivot = abs(d).argmax(1)
    sign = np.sign(d[np.arange(len(d)), pivot])
    ordered = sign[:, None] * d
    code = np.sign(ordered) * np.sqrt(abs(ordered))
    here = q[..., None] * a
    other = m - here
    assert other.min() >= -1e-10
    return code, sign, np.stack([here, other.clip(min=0)]).reshape(2, -1, 4, 2)


def encode(pair):
    z, q = pair
    x, s, j = from_reply(z[0], z[2], q[0])
    y, t, k = from_reply(z[1], z[2], q[1])
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(s, -t)
    np.testing.assert_allclose(j, k[::-1], atol=1e-10, rtol=0)
    return x, s, (z[:2] * q[..., None]).reshape(2, -1, 4, 2)


def inputs(pair, *args):
    before, after, pick = original_inputs(pair, *args)
    x = torch.from_numpy(encode(pair)[0])
    for a in (before, after):
        torch.testing.assert_close(a[0, :, 64:], x.abs(), atol=1e-12, rtol=0)
        a[..., 64:] = x
    return before, after, pick


def context(pair):
    _, sign, j = encode(pair)
    side = np.array([1.0, -1.0])[:, None] * sign[None, :]
    return torch.from_numpy(
        np.stack([j, np.broadcast_to(side[..., None, None], j.shape)])
    )


def calibrated(ctx, s):
    # s: [..., event, cause]. The reply axis is four positions from the end.
    j, side = ctx.unbind(0)
    tilted = j * torch.exp(math.log(2.0) * side * s.tanh()[..., None, :, :, None])
    total = tilted.sum(-4, keepdim=True)
    return (
        tilted
        * j.sum(-4, keepdim=True)
        / torch.where(total > 0, total, torch.ones_like(total))
    )


def posterior(mass, e):
    delivered = (1 - e) * mass + e * mass.flip(-4)
    return delivered / delivered.sum((-2, -1), keepdim=True)


def objective(ctx, s, y, stage):
    mass = calibrated(ctx, s)
    prob = posterior(mass, mem.study.trial.RATES.reshape(-1, 1, 1, 1, 1))
    tool = (prob[..., 1].sum(-1) - y).square()
    label = torch.nn.functional.one_hot(stage, 4)
    cause = (prob.sum(-1) - label).square().sum(-1)
    return tool + 0.25 * cause


def prepare(path):
    with (
        patch.object(aux.learn, "inputs", inputs),
        patch.object(tilt, "context", context),
        patch.object(aux, "objective", objective),
    ):
        return aux.prepare(path)


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    mem.head.io.save(doc, times, PATH, TIMES, 1849)
