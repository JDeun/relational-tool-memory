"""R3285–3293. Train a two-write reader for reliance after a delayed reply."""

import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_request as request
import rtm_carry_online_current_second_fit as base
import torch

prev = request.prev
data = prev.data
model = base.model
PATH = data.root / "rtm-autoresearch-3293-trust.npz"
METHODS = (*base.base.KINDS, "full", "common20")
SEED = 328501


def features(grid, first, second, arrival, next_step, corrected):
    e, q0, q1, v = np.moveaxis(grid, -1, 0)
    u = arrival[:, None, :, None, None]
    p = np.take_along_axis(first, u, axis=-1)[..., 0]
    q = np.take_along_axis(second, u, axis=-1)[..., 0]
    b = corrected[:, None]
    mean = q0 + e * (q1 - q0)
    expected = (b - e) * (q1 - q0)
    np.testing.assert_allclose(mean + expected, np.where(b, q1, q0), atol=1e-14, rtol=0)
    early = (arrival >= next_step)[:, None, :, None]

    def pack(*args):
        return np.stack(np.broadcast_arrays(1.0, *args), -1)

    left = pack(e, q0, q1, q1 - q0, np.sqrt(v), mean, (u[..., 0] - 2) / 63)
    right = pack(b, p, q, q - p, expected, early, p - mean)
    rows = np.stack([left, right], -2)
    assert rows.shape == (7, 2, 256, 9, 2, 8) and np.isfinite(rows).all()
    assert abs(rows).max() <= 1 + 1e-12
    return rows


def inputs():
    d = prev.load()
    rows = features(
        request.inputs(),
        *[d[k] for k in ("first", "second", "arrival", "nextStep", "corrected")],
    )
    return d, rows


def training(d, rows):
    assert data.POLICIES[0] == "error"
    p = d["first"][:5]
    delta = d["second"][:5] - p
    y = d["targets"][:5, None, :, None]
    prob = d["weight"][:5, :, 0]
    b = 2 * ((y - p) * delta).sum(-1) * prob
    a = (delta**2).sum(-1) * prob
    return tuple(
        torch.from_numpy(v.reshape(2560, 9, *v.shape[4:])) for v in (rows[:5], b, a)
    )


def order():
    return np.random.default_rng(SEED).permutation(2560).reshape(640, 4)


def ratio(s):
    return torch.sigmoid(math.log(4) + 2 * s)


def train(reader, batch, kind):
    rows, b, a = batch
    w = model.policy.policy.initial(kind).requires_grad_()
    assert w.numel() == (127 if kind == "mlp" else 128)
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    for j, group in enumerate(order()):
        opt.zero_grad(set_to_none=True)
        z = model.read(reader, rows[group].reshape(-1, 2, 8), w, kind)
        alpha = ratio(z.reshape(4, 9))
        loss = (a[group] * alpha.square() - b[group] * alpha).sum(1).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
        if (j + 1) % 160 == 0:
            print(kind, j + 1, flush=True)
    return w.detach().numpy(), np.array(losses)


def run(path, out):
    d, rows = inputs()
    batch = training(d, rows)
    unique, index = np.unique(rows[5:].reshape(-1, 16), axis=0, return_inverse=True)
    test = torch.from_numpy(unique.reshape(-1, 2, 8))
    started = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    with np.load(base.rank.PATH) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
    timing = {"setup": perf_counter() - started, "fit": {}, "read": {}}
    print("setup", timing["setup"], "test inputs", len(test), flush=True)
    doc = {
        "source": np.array(prev.LOCK),
        "inputs": np.array(request.SOURCES),
        "order": order(),
        "unique": unique,
        "index": index.reshape(2, 2, 256, 9),
    }
    for k in base.FIT:
        start = perf_counter()
        doc["w_" + k], doc["loss_" + k] = train(reader, batch, k)
        timing["fit"][k] = perf_counter() - start
        print("fit", k, timing["fit"][k], flush=True)
    base.predict(reader, doc, test, timing)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 0])
    model.save(out, doc)
    with out.with_suffix(".json").open("x") as f:
        print(json.dumps(timing, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else PATH)
