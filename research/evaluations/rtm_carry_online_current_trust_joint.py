"""R2487–2491. Jointly train RTM writes and a time-dependent four-output reader."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_trust_traces as traces
import torch

train = traces.train
model = train.model
PATH = train.PATH.with_name("rtm-autoresearch-2491-joint.npz")
FIT = ("internal", "permuted", "direct", "mixed", "mlp6", "mlp64", "constant")
READ = (*FIT, "linearized", "relationOff", "experienceOff")
WIDTH = {"mlp6": 6, "mlp64": 64}
D = torch.float64


def initialize(k):
    theta = torch.zeros((5, 14), dtype=D)
    theta[0, 0] = 2.2
    theta[1:] = (
        torch.randn((4, 14), generator=torch.Generator().manual_seed(248701), dtype=D)
        * 0.05
    )
    if k == "constant":
        return torch.empty(0, dtype=D), theta[:1].clone()
    if k in WIDTH:
        n = WIDTH[k]
        w = torch.zeros(21 * n + 4, dtype=D)
        w[: 16 * n] = 0.1 * torch.randn(
            16 * n, generator=torch.Generator().manual_seed(167301), dtype=D
        )
    else:
        w = model.net.initial()
    return w, theta


def read(reader, x, w, k):
    if k == "constant":
        return x.new_zeros((len(x), 4))
    if k in WIDTH:
        n = WIDTH[k]
        a, b, c, d = w.split([16 * n, n, 4 * n, 4])
        h = (x.flatten(1) @ a.reshape(16, n) + b).tanh()
        v = h @ c.reshape(n, 4) + d
        return v - v.mean(-1, keepdim=True)
    z = model.write(x, w)
    if k in ("relationOff", "experienceOff"):
        z = z * z.new_tensor([1, 0] if k == "relationOff" else [0, 1])
        k = "internal"
    return reader.score(z, "mixed" if k == "linearized" else k)


def alpha(score, theta, features):
    coeff = theta[0].expand(*score.shape[:-1], 14)
    if len(theta) == 5:
        coeff = coeff + score.tanh() @ theta[1:]
    return (features @ coeff.unsqueeze(-1)).squeeze(-1).sigmoid()


def data():
    b, full, y, when, wrong = train.paths()
    x, f, _ = train.features(b, full, when, np.arange(4), wrong)
    d = f - b
    features = traces.features(x, d, True)
    with np.load(train.data.PATH) as doc:
        rows = doc["x"]
        held = doc["test_x"]
    return tuple(torch.from_numpy(v) for v in (rows, features, d, b - y, held))


def learn(reader, batch, k):
    rows, features, d, residual, _ = batch
    w, t = initialize(k)
    params = [t] if k == "constant" else [w, t]
    opt = torch.optim.Adam([v.requires_grad_() for v in params], lr=0.01)
    weight = torch.from_numpy(train.W)
    losses = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        raw = read(reader, rows[i].reshape(36, 2, 8), w, k).reshape(9, 4, 4)
        a = alpha(raw, t, features[i])
        error = residual[i] + d[i] * a
        loss = (weight @ error.square().sum(-1)).mean()
        loss.backward()
        assert all(v.grad.isfinite().all() for v in params)
        opt.step()
        losses.append(loss.item())
    return w.detach(), t.detach(), np.array(losses)


@torch.no_grad()
def audit(reader, x, w):
    z = model.write(x, w)
    corners = model.net.corners(z)
    full = reader.full(corners)
    cached = reader.logits(corners)
    expected = model.net.joint(full) / reader.scale[False]
    raw = read(reader, x, w, "internal")
    errors = [(full - cached).abs().max(), (raw - expected).abs().max()]
    for k in ("relationOff", "experienceOff"):
        errors.append(read(reader, x, w, k).abs().max())
        errors.append((raw - read(reader, x, w, "internal")).abs().max())
    result = torch.stack(errors)
    assert result.max() < 1e-8
    return result.numpy()


@torch.no_grad()
def predict(reader, rows, stored):
    flat = rows.reshape(-1, 2, 8)
    scores = []
    times = {}
    for k in READ:
        w = torch.from_numpy(stored[k if k in FIT else "internal"])
        start = perf_counter()
        s = torch.cat([read(reader, x, w, k) for x in flat.split(256)])
        times[k] = perf_counter() - start
        assert s.isfinite().all() and abs(s.sum(-1)).max() < 1e-9
        if k in ("relationOff", "experienceOff"):
            assert s.abs().max() < 1e-10
            s.zero_()
        scores.append(s.reshape(*rows.shape[:-2], 4).numpy())
        print("read", k, times[k], flush=True)
    stored["scores"] = np.stack(scores)
    return times


def run(path):
    batch = data()
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    ref = train.old.score.test
    assert model.sha(ref.PATHS["0.8B"]) == ref.LOCKS[0]
    with np.load(ref.PATHS["0.8B"]) as doc:
        np.testing.assert_array_equal(doc["mixed"], reader.h[False].numpy())
        assert float(doc["scale"]) == reader.scale[False]
    stored = {
        "input": np.array(train.old.SOURCE),
        "names": np.array(READ),
        "order": model.order().numpy(),
        "ids": np.array(model.net.base.IDS),
        "scales": np.array([reader.scale[False], reader.scale[True]]),
    }
    times = {"setup": perf_counter() - start, "train": {}}
    print("ready", times["setup"], flush=True)
    for k in FIT:
        start = perf_counter()
        w, t, loss = learn(reader, batch, k)
        times["train"][k] = perf_counter() - start
        stored[k] = w.numpy()
        stored[k + "_theta"] = t.numpy()
        stored[k + "_loss"] = loss
        print("train", k, times["train"][k], flush=True)
    held = batch[-1]
    stored["checks"] = audit(
        reader, held.reshape(-1, 2, 8)[::864], torch.from_numpy(stored["internal"])
    )
    times["read"] = predict(reader, held, stored)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    assert all(v.grad is None for v in reader.base.net.model.parameters())
    stored["ordinary"] = np.array([6, 0])
    model.save(PATH, stored)
    if not PATH.with_suffix(".json").exists():
        with PATH.with_suffix(".json").open("x") as f:
            print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
