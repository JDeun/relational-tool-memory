"""R2413–2415. Fit how much to trust the same verified observation."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_trust_data as data
import torch

rank = data.score.train
model = data.model
FIT = ("internal", "direct", "mixed", "mlp")
READ = (*FIT, "relationOff", "linearized")
PATH = data.PATH.with_name("rtm-autoresearch-2415-trust.npz")


def optimum(g, d, weight):
    # Convex loss in the mixture fraction, constrained to [0,1].
    w = weight.expand_as(g)
    a = (w * (g + d)).sum()
    b = (w * d).sum()
    if b == 0:
        assert abs(a) < 1e-12
        return 0.5
    return float((a / (2 * b)).clamp(0, 1))


def load(lock):
    assert model.sha(data.PATH) == lock
    with np.load(data.PATH) as f:
        assert (
            str(f["train"]) == data.score.TRAIN
            and str(f["development"]) == data.score.previous.LOCK
        )
        x, g, d, dev = [torch.from_numpy(f[k]) for k in ("x", "g", "d", "test_x")]
    assert x.shape == (128, 9, 4, 2, 8) and dev.shape == (384, 9, 4, 2, 8)
    assert g.shape == d.shape == x.shape[:3] and d.min() >= 0
    w = rank.W[None, :, None]
    wrong = x[..., 1, 3]
    assert ((wrong == 0) | (wrong == 1)).all()
    constants = np.array(
        [optimum(g, d, w), *[optimum(g, d, w * (wrong == i)) for i in range(2)]]
    )
    return (x, g, d), dev, constants


def utility(s, g, d):
    a = (2 * s).sigmoid()
    return a * g + a * (1 - a) * d


def fit(reader, batch, k):
    x, g, d = batch
    w = model.policy.policy.initial(k).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    for i in model.order().tolist():
        opt.zero_grad(set_to_none=True)
        s = model.read(reader, x[i].reshape(-1, 2, 8), w, k).reshape(9, 4)
        loss = -(rank.W @ utility(s, g[i], d[i])).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
    return w.detach().numpy(), np.array(losses)


@torch.no_grad()
def predict(reader, stored, dev):
    rows = dev.reshape(-1, 2, 8)
    stored["checks"] = model.audit(
        reader, rows[:: len(rows) // 16], torch.from_numpy(stored["internal"])
    )
    scores = []
    times = {}
    for k in READ:
        w = torch.from_numpy(stored[k if k in FIT else "internal"])
        start = perf_counter()
        s = torch.cat(
            [model.read(reader, b, w, rank.route(k)) for b in rows.split(256)]
        )
        times[k] = perf_counter() - start
        print("read", k, times[k], flush=True)
        assert s.isfinite().all()
        if k == "relationOff":
            assert s.abs().max() < 1e-10
            s.zero_()
        if k in ("mixed", "linearized"):
            a = w[0] @ reader.h[False][3] @ w[1].T / reader.scale[False]
            torch.testing.assert_close(
                ((rows[:, 0] @ a) * rows[:, 1]).sum(-1), s, rtol=0, atol=1e-10
            )
            stored[k + "_matrix"] = a.numpy()
        scores.append(s.reshape(dev.shape[:3]).numpy())
    stored["scores"] = np.stack(scores)
    return times


def run(path, lock):
    batch, dev, constants = load(lock)
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    ref = data.score.test.PATHS["0.8B"]
    assert model.sha(ref) == data.score.test.LOCKS[0]
    with np.load(ref) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["mixed"])
        assert reader.scale[False] == float(f["scale"])
    stored = {
        "source": np.array(lock),
        "constants": constants,
        "order": model.order().numpy(),
        "names": np.array(READ),
    }
    times = {"setup": perf_counter() - start, "train": {}}
    for k in FIT:
        start = perf_counter()
        stored[k], stored[k + "_loss"] = fit(reader, batch, k)
        times["train"][k] = perf_counter() - start
        print("train", k, times["train"][k], flush=True)
    times["read"] = predict(reader, stored, dev)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    stored["ordinary"] = np.array([6, 0])
    model.save(PATH, stored)
    if not PATH.with_suffix(".json").exists():
        with PATH.with_suffix(".json").open("x") as f:
            print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), sys.argv[2])
