"""R2098–2099. Conditional joint recovery writes above a frozen direct MLP."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_bias as bias
import torch

model = bias.model
WEIGHTS = bias.PATH.with_name("rtm-autoresearch-2098-conditional-weights.npz")
PATH = bias.PATH.with_name("rtm-autoresearch-2099-conditional.npz")
TIMES = bias.PATH.with_name("rtm-autoresearch-2099-times.json")
NAMES = (*model.FIT, "relationOff", "latest", "average", "base", "restore", "exact")


def center(x):
    return (x * bias.WEIGHT[None, :, None, None, None]).sum(1).mean(0)


@torch.no_grad()
def prepare():
    assert (
        model.sha(model.WEIGHTS) == bias.scale.transfer.WEIGHTS
        and model.sha(model.PATH) == bias.BASE
    )
    train, held = model.load(bias.LOCK)
    mu = center(train[0])
    assert mu.shape == (8, 2, 8)
    with np.load(model.WEIGHTS) as f:
        w = torch.from_numpy(f["mlp"])

    def combine(batch):
        x, *rest = batch
        base = model.read(None, x.reshape(-1, 2, 8), w, "mlp").reshape(x.shape[:3])
        return (x - mu, *rest, base)

    a, b = combine(train), combine(held)
    with np.load(model.PATH) as f:
        np.testing.assert_allclose(b[-1], f["scores"][4], atol=1e-12, rtol=0)
    return a, b, mu


def fit(reader, batch, y, k):
    x, m, h, p, t, base = batch
    w = model.policy.policy.initial(k).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        s = model.read(reader, x[i].flatten(0, 1), w, k).reshape(9, 8)
        pred = model.project(4 * s, m[i], h[i], p[i], t[i], persistent=base[i])
        loss = ((pred - y[i]).square().mean(1) * bias.WEIGHT).sum()
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
    return w.detach(), np.array(losses)


@torch.no_grad()
def read(reader, x, w, k):
    return torch.cat(
        [model.read(reader, b, w, k) for b in x.reshape(-1, 2, 8).split(256)]
    ).reshape(x.shape[:3])


def predictions(held, scores, avg):
    _, m, h, p, t, base = held
    result = [model.project(4 * s, m, h, p, t, persistent=base) for s in scores]
    result.append(
        model.project(4 * scores[0], m, h, p, t, latest=True, persistent=base)
    )
    result.append(model.project(4 * avg.expand_as(base), m, h, p, t, persistent=base))
    result.append(model.project(base, m, h, p, t))
    with np.load(model.PATH) as f:
        prior = f["forecast"]
    for a in (result[5], result[-1]):
        np.testing.assert_allclose(a, prior[4], rtol=0, atol=1e-12)
    result.extend([p, torch.from_numpy(prior[-1])])
    out = torch.stack(result).numpy()
    assert out.shape == (len(NAMES), 384, 9, 64)
    assert np.isfinite(out).all() and -1e-12 <= out.min() <= out.max() <= 1 + 1e-12
    return out


def run(path):
    train, held, mu = prepare()
    data, _ = model.inputs.training.receipts.prior.data.timing.read()
    y = torch.from_numpy(
        np.array([r["y"] for r in data["sets"][:4]], float).reshape(128, 64)
    )
    times = {"train": {}, "read": {}}
    reader = model.net.Reader(path)
    ordinary = reader.base.net.ordinary()
    doc = {
        "source": np.array(bias.LOCK),
        "base": np.array(bias.scale.transfer.WEIGHTS),
        "mu": mu.numpy(),
        "schedule": model.order().numpy(),
        "prompt": np.array(model.net.base.PROMPT),
        "ids": np.array(model.net.base.IDS),
        "scale": np.array(reader.scale[False]),
    }
    for k in model.FIT:
        start = perf_counter()
        w, loss = fit(reader, train, y, k)
        times["train"][k] = perf_counter() - start
        doc[k] = w.numpy()
        doc[k + "_loss"] = loss
        print(k, "train", times["train"][k], flush=True)
    w = torch.from_numpy(doc["internal"])
    samples = held[0].reshape(-1, 2, 8)[::1728]
    checks = model.audit(reader, samples, w)
    with torch.no_grad():
        for j in range(2):
            z = samples.clone()
            z[:, j] = 0
            assert model.read(reader, z, w, "internal").abs().max() < 1e-10
    training = read(reader, train[0], w, "internal")
    avg = bias.means(training)[1]
    doc["trainScores"] = training.numpy()
    doc["avg"] = avg.numpy()
    model.save(WEIGHTS, doc)
    scores = []
    for k in NAMES[:6]:
        w = torch.from_numpy(doc["internal" if k == "relationOff" else k])
        start = perf_counter()
        scores.append(read(reader, held[0], w, k))
        times["read"][k] = perf_counter() - start
        print(k, "read", times["read"][k], flush=True)
    scores = torch.stack(scores)
    result = predictions(held, scores, avg)
    assert ordinary.shape == (6, 248320) and torch.equal(
        ordinary, reader.base.net.ordinary()
    )
    model.save(
        PATH,
        {
            "forecast": result,
            "scores": scores.numpy(),
            "names": np.array(NAMES),
            "weights": np.array(model.sha(WEIGHTS)),
            "checks": checks,
            "ordinary": np.array([6, 0]),
        },
    )
    if not TIMES.exists():
        with TIMES.open("x") as f:
            json.dump(times, f, sort_keys=True, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
