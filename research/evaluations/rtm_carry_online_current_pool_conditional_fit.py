"""R2704–2709. Train both Qwen RTM writes with separate regime and outcome weights."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_pool_regimes_score as reg
import rtm_carry_online_current_trust_joint as joint
import torch

train = joint.train
model = joint.model
SOURCE = "a468de899a2bace1a78fe3b2244f058afab377db2c2e49e9f67fb54e170a4ccb"
PATH = reg.reg.PATH.with_name("rtm-autoresearch-2709-conditional.npz")
FIT = (*joint.FIT, "shared")
READ = (*joint.READ, "shared")


def inputs(b, f, stats):
    reg.reg.validate(stats, b, f)
    z0, h0, z1, h1 = np.moveaxis(stats, -1, 0)
    np.testing.assert_array_equal(z0 == 1, z1 == 1)

    def start(z, h, v):
        return np.stack([z, reg.ratio(h, z), reg.ratio(v - h, 1 - z)], -1)

    pair = np.stack([start(z0, h0, b), start(z1, h1, f)], -2)
    assert np.isfinite(pair).all() and pair.min() > -1e-10 and pair.max() < 1 + 1e-10
    return pair


def batch():
    b, q, y, when, wrong = train.paths()
    x, f, _ = train.features(b, q, when, np.arange(4), wrong)
    design = joint.traces.features(x, f - b, True)
    pair = inputs(b, f, reg.load(SOURCE, False))
    assert model.sha(train.data.PATH) == train.old.SOURCE
    with np.load(train.data.PATH) as src:
        rows, dev = src["x"], src["test_x"]
    return tuple(torch.from_numpy(v) for v in (rows, design, pair, y, dev))


def kind(k):
    return "internal" if k == "shared" else k


def initialize(k):
    w, t = joint.initialize(kind(k))
    theta = t.repeat(1 if k == "shared" else 3, 1, 1)
    if k != "shared":
        theta[1, 0, 0] = -2.2
    return w, theta


def blend(pair, a):
    z, u, v = torch.lerp(pair[..., 0, :], pair[..., 1, :], a).unbind(-1)
    return z * u + (1 - z) * v


def strength(raw, theta, x):
    return torch.stack([joint.alpha(raw, t, x) for t in theta], -1)


def learn(reader, data, k):
    rows, features, pair, y, _ = data
    w, t = initialize(k)
    params = [t] if k == "constant" else [w, t]
    opt = torch.optim.Adam([v.requires_grad_() for v in params], lr=0.01)
    weight = torch.from_numpy(train.W)
    losses = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        raw = joint.read(reader, rows[i].reshape(36, 2, 8), w, kind(k)).reshape(9, 4, 4)
        p = blend(pair[i], strength(raw, t, features[i]))
        loss = (weight @ (p - y[i]).square().sum(-1)).mean()
        loss.backward()
        assert all(v.grad.isfinite().all() for v in params)
        opt.step()
        losses.append(loss.item())
    if k != "constant":
        assert (w.detach() - initialize(k)[0]).abs().max() > 0
    return w.detach(), t.detach(), np.asarray(losses)


def run(path):
    data = batch()
    start = perf_counter()
    reader = model.net.Reader(path)
    ordinary = reader.base.net.ordinary()
    ref = train.old.score.test
    assert model.sha(ref.PATHS["0.8B"]) == ref.LOCKS[0]
    with np.load(ref.PATHS["0.8B"]) as doc:
        np.testing.assert_array_equal(doc["mixed"], reader.h[False].numpy())
        assert float(doc["scale"]) == reader.scale[False]
    saved = {
        "input": np.array(train.old.SOURCE),
        "source": np.array(SOURCE),
        "names": np.array(READ),
        "order": model.order().numpy(),
        "ids": np.array(model.net.base.IDS),
        "scales": np.array([reader.scale[False], reader.scale[True]]),
    }
    times = {"setup": perf_counter() - start, "train": {}}
    print("ready", times["setup"], flush=True)
    for k in FIT:
        start = perf_counter()
        w, t, loss = learn(reader, data, k)
        times["train"][k] = perf_counter() - start
        saved[k] = w.numpy()
        saved[k + "_theta"] = t.numpy()
        saved[k + "_loss"] = loss
        print("train", k, times["train"][k], flush=True)
    dev = data[-1]
    saved["checks"] = np.stack(
        [
            joint.audit(
                reader, dev.reshape(-1, 2, 8)[::864], torch.from_numpy(saved[k])
            )
            for k in ("internal", "shared")
        ]
    )
    times["read"] = joint.predict(reader, dev, saved)
    with torch.no_grad():
        start = perf_counter()
        scores = torch.cat(
            [
                joint.read(reader, x, torch.from_numpy(saved["shared"]), "internal")
                for x in dev.reshape(-1, 2, 8).split(256)
            ]
        )
        times["read"]["shared"] = perf_counter() - start
        saved["scores"] = np.concatenate(
            [saved["scores"], scores.numpy().reshape(1, *dev.shape[:-2], 4)]
        )
        assert np.isfinite(saved["scores"]).all()
    assert ordinary.shape == (6, 248320) and torch.equal(
        ordinary, reader.base.net.ordinary()
    )
    assert all(v.grad is None for v in reader.base.net.model.parameters())
    saved["ordinary"] = np.array([6, 0])
    model.save(PATH, saved)
    if not PATH.with_suffix(".json").exists():
        with PATH.with_suffix(".json").open("x") as file:
            print(
                json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=file
            )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))
