"""R1714. Learn a bounded log odds adjustment on top of delayed-correction evidence."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_cause_reply_history as hist
import torch

seal, net = hist.seal, hist.train.training.net
ARMS = hist.train.training.ARMS
PATH = seal.root / "rtm-autoresearch-1714-adjust.npz"
TIMES = seal.root / "rtm-autoresearch-1714-times.json"
LOCK = "a645c3bcc8a77b01d8d4185bd9a267db5f0d78fe9f7b6615b8aba8a6e8e7eca9"


def encode(z):
    received = z[:2]
    omit = np.broadcast_to(z[2], received.shape)
    return torch.from_numpy(np.stack([omit, received], 2).reshape(2, -1, 16) / 2)


def offset(score):
    return 2 * (score[..., 2] - score[..., 1]).tanh()


def adjust(w, delta):
    a = w * delta.exp()
    return a / (1 - w + a)


def response(reader, x, matrix, kind):
    z = net.base.write(x, matrix)
    if kind in ("no_relation", "no_episode"):
        z = z * z.new_tensor([kind == "no_relation", kind == "no_episode"])
        kind = "internal"
    return offset(reader.score(z, kind.removeprefix("same_")))


def train(reader, kind, inputs, y, order):
    x, p, weight, mass = inputs
    w = net.initial().requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    start = perf_counter()
    for i, ids in enumerate(order):
        opt.zero_grad(set_to_none=True)
        s = response(reader, x[:, ids].reshape(-1, 16), w, kind).reshape(2, 1, -1)
        if not i:
            assert s.detach().abs().max() <= 1e-10
        a = adjust(weight[:, :, ids], s)
        base = p[:2, None, ids]
        pred = base + a * (p[2, ids] - base)
        loss = ((pred - y[ids]).square() * mass[:, :, ids]).sum((0, 1)).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        if not i:
            first = w.grad[1].norm().item()
            assert first > 0
        opt.step()
        losses.append(loss.item())
    elapsed = perf_counter() - start
    print("fit", kind, first, elapsed, flush=True)
    return w.detach(), losses, first, elapsed


def training():
    n, seen, q, z = hist.inputs(hist.train.PATH, hist.TRAIN)
    x = encode(z)
    p = torch.from_numpy(z[..., 1].sum(-1))
    w = hist.recover(
        q[:, None, :], hist.posterior(n)["updated"], (np.arange(8)[:, None] <= n) & seen
    )
    mass = sum(hist.event_mass(n, r) for r in hist.REGIMES) / 2
    np.testing.assert_allclose(mass.sum((0, 1)), 1, rtol=0, atol=1e-12)
    return x, p, torch.from_numpy(w), torch.from_numpy(mass)


@torch.no_grad()
def infer(reader, x, weights):
    values = []
    elapsed = {}
    for kind in ARMS:
        start = perf_counter()
        w = weights.get(kind, weights["internal"])
        out = torch.cat(
            [response(reader, b, w, kind) for b in x.reshape(-1, 16).split(128)]
        ).reshape(2, -1)
        assert out.isfinite().all() and out.abs().max() <= 2
        elapsed[kind] = perf_counter() - start
        print("read", kind, elapsed[kind], flush=True)
        values.append(out)
    return torch.stack(values), elapsed


@torch.no_grad()
def verify(reader, x, w, values):
    ids = torch.arange(16) * 1024 + torch.tensor([63, 137, 448, 671] * 4)
    errors = {}
    for i in range(2):
        rows = x[i, ids]
        z = net.base.write(rows, w)
        raw = reader.full(net.corners(z))
        expected = offset(net.joint(raw) / reader.scale[False])
        errors[f"full{i}"] = float((expected - values[0, i, ids]).abs().max())
    replay = response(reader, x[0, ids], w, "internal")
    errors["restore"] = float((replay - values[0, 0, ids]).abs().max())
    for kind in ("no_episode", "no_relation"):
        errors[kind] = float(values[ARMS.index(kind)].abs().max())
    assert max(errors.values()) <= 1e-8
    return ids, errors


def prepare(path):
    assert seal.sha(hist.PATH) == LOCK
    _, y, order = net.base.training()
    batch = training()
    _, seen, _, held = hist.inputs(hist.noise.pairs.PATH, hist.noise.full.trial.LOCK)
    x = encode(held)
    start = perf_counter()
    reader = net.Reader(path)
    times = {"model": perf_counter() - start}
    before = reader.base.net.ordinary()
    trained = [train(reader, k, batch, y, order) for k in net.KINDS]
    matrices, traces, first, elapsed = zip(*trained, strict=True)
    times["fit"] = dict(zip(net.KINDS, elapsed, strict=True))
    weights = dict(zip(net.KINDS, matrices, strict=True))
    values, times["read"] = infer(reader, x, weights)
    assert values[:, :, ~seen].abs().max() <= 1e-10
    ids, checks = verify(reader, x, weights["internal"], values)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    return {
        "history": np.array(LOCK),
        "training": np.array(hist.TRAIN),
        "matrix": torch.stack(matrices).numpy(),
        "losses": np.array(traces),
        "firstGrad": np.array(first),
        "names": np.array(ARMS),
        "offset": values.numpy(),
        "ids": ids.numpy(),
        "checkNames": np.array(list(checks)),
        "checks": np.array(list(checks.values())),
        "ordinary": np.array([6, 248320, 0]),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    hist.train.training.trial.fit.save(doc, times, PATH, TIMES, 1714)
