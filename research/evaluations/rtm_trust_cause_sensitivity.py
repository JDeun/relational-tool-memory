"""R1761. Read the sensitivity of two state posteriors inside frozen Qwen."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_cause_attention_fit as io
import rtm_trust_cause_source_training as data
import rtm_trust_cause_three_score as grade
import torch

three = grade.learn
reader, early, net = three.reader, three.early, three.net
ARMS = three.fit.fit.ARMS
POLICY = data.limit.prev.repair.STOP
LOCK = "bf450ccf08e5aa17d317b3d48f70824b1fea4580c136ba5da6a1d36209b8b129"
PATH = reader.root / "rtm-autoresearch-1761-sensitivity.npz"
TIMES = reader.root / "rtm-autoresearch-1761-times.json"


def coefficients(index, q, actions):
    # Probability placed on the flipped branch after observing the delivery.
    # The bit is available to the simulator only, never to the two forward passes.
    a = np.zeros((*index.shape, 256))
    assert actions.shape == a.shape[::2]
    for t, r in enumerate(early.RATES):
        i, j = np.nonzero(index == t)
        bit = early.BITS[None, :, t]
        err = early.flip(r[early.PREFIX[None, :, t]], q[bit, i[:, None], j[:, None]])
        wait = 1 - ((actions[i] >> t) & 1)
        a[i, j] = wait * np.where(bit, 1 - err, err)
    assert a.min() >= 0 and a.max() <= 1
    return a


def moments(a):
    return torch.from_numpy(
        np.stack([v @ early.MASS for v in (a, a * a)]).reshape(2, -1)
    )


def expected(p, y, m):
    # E[(p0-y + a*(p1-p0))**2] computed without path sampling.
    e = p[0] - y
    d = p[1] - p[0]
    return e.square() + 2 * e * d * m[0] + d.square() * m[1]


def encode(z, alt):
    a, b = [torch.from_numpy(v[:2].reshape(2, -1, 8)) for v in (z, alt)]
    return torch.cat([a, a + 10 * (b - a)], -1) / 2


def inputs():
    assert (
        reader.sha(data.PATH) == LOCK
        and reader.sha(data.source.PATH) == data.limit.SOURCE
    )
    train = early.read(True)
    _, held = reader.inputs()
    assert (
        reader.sha(reader.panel.PATH)
        == "208afe780e21a0aecdd4b0cf48dc5cc4c646ddac7f58c27f64ace853ffa01e76"
    )
    with np.load(data.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == early.seal.hist.TRAIN
        x = encode(train[4], f["joint"])
    with np.load(data.source.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == ("latest", "all")
        rows = encode(held[4], f["joint"][1])
    for tensor, d in ((x, train), (rows, held)):
        before = d[1].ravel() < 0
        np.testing.assert_allclose(
            tensor[:, before, :8], tensor[:, before, 8:], atol=1e-10, rtol=0
        )
        tensor[:, before, 8:] = tensor[:, before, :8]
    return train, held, x, rows


def masks(train):
    controls = grade.load(POLICY)
    cuts = three.plan.plan(early.opportunities(train))
    x, margin = three.features(train, cuts)
    with np.load(three.PATH, allow_pickle=False) as f:
        w = torch.from_numpy(f["matrix"][net.KINDS.index("direct")])
    z = net.base.write(x.reshape(-1, 16), w)
    s = three.fit.fit.offset(net.Reader.score(None, z, "direct")).reshape(2, 128, 8)
    return three.choose(margin, s), controls["direct"]


def revise(x, s):
    return net.base.revise(torch.cat([x[:, :8], x[:, :8]], -1), s)


def writes(x, w):
    if x.shape[-1] == 16:
        return net.base.write(x, w)
    assert x.shape[-1] == 24
    return torch.stack((x[:, 8:16] @ w[0], x[:, 16:] @ w[1]), -1)


def forecast(model, x, w, k):
    z = writes(x, w)
    if k in ("no_episode", "no_relation"):
        z = z * z.new_tensor([k == "no_relation", k == "no_episode"])
        k = "internal"
    return revise(x, model.score(z, k.removeprefix("same_")))


def fit(model, k, x, m, y, order, importance=None):
    start = perf_counter()
    w = net.initial().requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    for i, ids in enumerate(order):
        opt.zero_grad(set_to_none=True)
        b = x[:, ids].reshape(-1, x.shape[-1])
        z = forecast(model, b, w, k)
        if not i:
            torch.testing.assert_close(
                z, 2 * b[:, :8].reshape(-1, 4, 2), atol=1e-10, rtol=0
            )
        p = z[..., 1].sum(-1).reshape(2, -1)
        errors = expected(p, y[ids], m[:, ids])
        loss = (
            errors.mean() if importance is None else (errors * importance[ids]).mean()
        )
        loss.backward()
        assert w.grad.isfinite().all()
        if not i:
            first = w.grad[1].norm().item()
            assert first > 0
        opt.step()
        trace.append(loss.item())
    elapsed = perf_counter() - start
    print("fit", k, elapsed, first, flush=True)
    return w.detach(), trace, first, elapsed


@torch.no_grad()
def infer(model, rows, weights):
    flat = rows.reshape(-1, rows.shape[-1])
    times = {}
    out = []
    for k in ARMS:
        start = perf_counter()
        w = weights.get(k, weights["internal"])
        z = torch.cat([forecast(model, b, w, k) for b in flat.split(128)])
        assert z.isfinite().all() and z.min() >= 0 and z.max() <= 1 + 1e-12
        times[k] = perf_counter() - start
        if k in ("no_episode", "no_relation"):
            torch.testing.assert_close(
                z, 2 * flat[:, :8].reshape(-1, 4, 2), atol=1e-10, rtol=0
            )
        out.append(z[..., 1].sum(-1).reshape(2, 256, 64))
        print("read", k, times[k], flush=True)
    ids = torch.arange(16) * 1024 + torch.tensor([63, 137, 448, 671] * 4)
    err = {}
    for j in (0, 1):
        v = rows[j, ids]
        w = weights["internal"]
        z = writes(v, w)
        raw = model.full(net.corners(z))
        expected = revise(v, net.joint(raw) / model.scale[False])
        cached = forecast(model, v, w, "internal")
        err[f"raw{j}"] = float((raw - model.logits(net.corners(z))).abs().max())
        err[f"joint{j}"] = float((expected - cached).abs().max())
        err[f"restore{j}"] = float(
            (cached[..., 1].sum(-1) - out[0][j].flatten()[ids]).abs().max()
        )
    assert max(err.values()) <= 1e-8
    return torch.stack(out), times, ids, err


def prepare(path, importance=None, load_inputs=inputs):
    train, held, x, rows = load_inputs()
    a, b = masks(train)
    m = moments(coefficients(train[1], train[2], a))
    _, y, order = net.base.training()
    start = perf_counter()
    model = net.Reader(path)
    times = {"model": perf_counter() - start}
    before = model.base.net.ordinary()
    fits = [fit(model, k, x, m, y, order, importance) for k in net.KINDS]
    ws, traces, first, elapsed = zip(*fits, strict=True)
    times["fit"] = dict(zip(net.KINDS, elapsed, strict=True))
    weights = dict(zip(net.KINDS, ws, strict=True))
    p, times["read"], ids, checks = infer(model, rows, weights)
    for k in ("no_episode", "no_relation"):
        np.testing.assert_allclose(
            p[ARMS.index(k)].numpy(), held[3][:2], rtol=0, atol=1e-10
        )
    assert before.shape == (6, 248320) and torch.equal(
        before, model.base.net.ordinary()
    )
    return {
        "names": np.array(ARMS),
        "training": np.array(LOCK),
        "held": np.array(data.limit.SOURCE),
        "policy": np.array(POLICY),
        "matrix": torch.stack(ws).numpy(),
        "losses": np.array(traces),
        "firstGrad": np.array(first),
        "order": order.numpy(),
        "trainMask": a,
        "heldMask": b,
        "prob": p.numpy(),
        "ids": ids.numpy(),
        "checks": np.array(list(checks.values())),
        "checkNames": np.array(list(checks)),
        "ordinary": np.array([6, 248320, 0]),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    io.save(doc, times, PATH, TIMES, 1761)
