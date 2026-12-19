"""R2437–2441. Learn within-group trust differences on paired histories."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_trust_train as train
import torch

fit = train.old.fit
model = train.model
port = train.port
W = fit.rank.W
PATH = port.DATA.with_name("rtm-autoresearch-2441-centered.npz")


def groups(x):
    wrong = x[..., 1, 3]
    assert wrong.shape[1:] == (9, 4) and ((wrong == 0) | (wrong == 1)).all()
    return 2 * torch.arange(4) + wrong.long()


def total(v, index):
    return torch.zeros(8, dtype=v.dtype).scatter_add(
        0, index.flatten(), (v * W[None, :, None]).flatten()
    )


def mean(v, index):
    mass = total(torch.ones_like(v), index)
    return total(v, index) / torch.where(mass > 0, mass, 1.0)


def constants(index, g, d):
    mass = total(d, index)
    assert (mass > 0).all()
    optimal = (total(g + d, index) / (2 * mass)).clamp(0, 1)
    return optimal, optimal.clamp(0.1, 0.9)


def adjust(z, index, base, center=None):
    v = z.tanh()
    if center is None:
        center = mean(v, index)
    return base[index] + 0.05 * (v - center[index])


def paired():
    p = model.order().reshape(2, 128)
    np.testing.assert_array_equal(
        p.sort(-1).values.numpy(), np.tile(np.arange(128), (2, 1))
    )
    return torch.stack((p, p.roll(-1, -1)), -1).reshape(-1, 2)


def learn(reader, batch, k, base):
    x, g, d = batch
    index = groups(x)
    w = model.policy.policy.initial(k).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    checks = []
    for pair in paired():
        opt.zero_grad(set_to_none=True)
        slot = index[pair]
        z = model.read(reader, x[pair].reshape(-1, 2, 8), w, k).reshape(2, 9, 4)
        a = adjust(z, slot, base)
        assert a.min() >= 0 and a.max() <= 1
        checks.append(total(a.detach() - base[slot], slot).abs().max().item())
        gain = a * g[pair] + a * (1 - a) * d[pair]
        loss = -(W @ gain).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(loss.item())
    assert max(checks) < 1e-12
    return w.detach().numpy(), np.array(losses), max(checks)


def mapping(raw, held, x, dev, base):
    slot = groups(x)
    target = groups(dev)
    centers = []
    values = []
    for first, last in zip(raw, held, strict=True):
        center = mean(torch.from_numpy(first).tanh(), slot)
        a = adjust(torch.from_numpy(last), target, base, center)
        assert a.min() >= 0 and a.max() <= 1
        centers.append(center.numpy())
        values.append(a.numpy())
    np.testing.assert_array_equal(
        values[fit.READ.index("relationOff")], base[target].numpy()
    )
    return np.stack(centers), np.stack(values)


def run(path):
    batch, dev, _ = fit.load(port.INPUT)
    x, g, d = batch
    opt, base = constants(groups(x), g, d)
    start = perf_counter()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    ref = train.old.score.test.PATHS["0.8B"]
    assert model.sha(ref) == train.old.score.test.LOCKS[0]
    with np.load(ref) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["mixed"])
        assert reader.scale[False] == float(f["scale"])
    stored = {
        "input": np.array(port.INPUT),
        "names": np.array(fit.READ),
        "pairs": paired().numpy(),
        "base": base.numpy(),
        "optimal": opt.numpy(),
    }
    times = {"setup": perf_counter() - start, "train": {}}
    for k in fit.FIT:
        start = perf_counter()
        w, loss, err = learn(reader, batch, k, base)
        times["train"][k] = perf_counter() - start
        stored[k] = w
        stored[k + "_loss"] = loss
        stored[k + "_error"] = np.array(err)
        print(k, err, times["train"][k], flush=True)
    times["trainingRead"] = fit.predict(reader, stored, x)
    for k in ("scores", "checks"):
        stored["train_" + k] = stored.pop(k)
    times["heldRead"] = fit.predict(reader, stored, dev)
    stored["centers"], stored["alpha"] = mapping(
        stored["train_scores"], stored["scores"], x, dev, base
    )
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
    run(Path(sys.argv[1]))
