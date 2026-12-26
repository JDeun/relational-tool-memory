"""R1732. Learn when to expedite one verification, keeping the readout fixed."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_cause_early_score as study
import torch

early, seal = study.early, study.seal
fit = seal.run.fit
net = fit.net
LOCK = "aa5f4a2a27cb6d8d43b39cdb86e90cb1fb6e5189e1f878579caaef39d5e0bb46"
PATH = seal.root / "rtm-autoresearch-1732-stop.npz"
TIMES = seal.root / "rtm-autoresearch-1732-times.json"
BITS = torch.from_numpy(early.BITS)
STEPS = torch.arange(8)


def features(data, limits):
    check, _, _, _, z = data
    x = fit.encode(z[:, check]).reshape(2, len(check), 8, 16)
    values = early.opportunities(data)
    margins = []
    for i, (v, l) in enumerate(zip(values, limits, strict=True)):
        current = v[..., 0]
        e = v[..., 1]
        wait = (1 - e) * l[0, :, 0] + e * l[1, :, 0]
        margin = (current - wait) / (current + wait + 1e-9)
        margins.append(margin[early.BITS[:, i], :, early.PREFIX[:, i]].T)
    return x, torch.from_numpy(np.stack(margins, -1))


def expand(offset):
    # Select only the delivered reply at each step of a simulated path.
    return offset.permute(1, 0, 2)[:, BITS, STEPS]


def chances(m):
    hazard = torch.sigmoid(4 * m[..., :7])
    remaining = (1 - hazard).cumprod(-1)
    sure = torch.ones_like(m[..., :1])
    return torch.cat([sure, remaining], -1) * torch.cat([hazard, sure], -1)


def choose(m):
    return (
        torch.cat([m[..., :7] >= 0, torch.ones_like(m[..., :1], dtype=torch.bool)], -1)
        .to(torch.int8)
        .argmax(-1)
        .numpy()
        .astype(np.int8)
    )


def order():
    rng = np.random.default_rng(173201)
    return np.stack([rng.permutation(128) for _ in range(16)]).reshape(512, 4)


def train(reader, kind, x, margin, gain, batches):
    w = net.initial().requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    start = perf_counter()
    mass = torch.from_numpy(early.MASS)
    for i, idx in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        s = fit.response(reader, x[:, idx].reshape(-1, 16), w, kind).reshape(2, 4, 8)
        if i == 0:
            assert s.detach().abs().max() <= 1e-10
        prob = chances(margin[idx] + expand(s))
        loss = -((prob * gain[idx]).sum(-1) @ mass).mean()
        loss.backward()
        assert w.grad.isfinite().all()
        if not i:
            first = w.grad[1].norm().item()
            assert first > 0
        opt.step()
        trace.append(loss.item())
    duration = perf_counter() - start
    print(kind, first, duration, np.mean(trace[:32]), np.mean(trace[-32:]), flush=True)
    return w.detach(), trace, first, duration


@torch.no_grad()
def verify(reader, x, matrix, values):
    ids = torch.arange(16) * 128 + torch.tensor([0, 19, 54, 95] * 4)
    errors = {}
    for b in (0, 1):
        z = net.base.write(x[b, ids], matrix)
        raw = reader.full(net.corners(z))
        expected = fit.offset(net.joint(raw) / reader.scale[False])
        errors[f"full{b}"] = float(abs(expected - values[0, b, ids]).max())
    replay = fit.response(reader, x[0, ids], matrix, "internal")
    errors["restore"] = float(abs(replay - values[0, 0, ids]).max())
    for name in ("no_episode", "no_relation"):
        errors[name] = float(values[fit.ARMS.index(name)].abs().max())
    assert max(errors.values()) <= 1e-8
    return ids, errors


def prepare(path):
    controls = study.load(LOCK)
    trainset = early.read(True)
    limits = early.thresholds(early.opportunities(trainset))
    x, m = features(trainset, limits)
    _, labels, _ = net.base.training()
    gain = torch.from_numpy(study.paths(trainset, labels.numpy().reshape(128, 64))[2])
    batches = order()
    rows, margin = features(early.read(), limits)
    np.testing.assert_array_equal(choose(margin), controls["value"])
    start = perf_counter()
    reader = net.Reader(path)
    times = {"model": perf_counter() - start}
    before = reader.base.net.ordinary()
    trained = [train(reader, k, x, m, gain, batches) for k in net.KINDS]
    matrices, traces, first, elapsed = zip(*trained, strict=True)
    times["fit"] = dict(zip(net.KINDS, elapsed, strict=True))
    weights = dict(zip(net.KINDS, matrices, strict=True))
    flat = rows.reshape(2, -1, 16)
    values, times["read"] = fit.infer(reader, flat, weights)
    ids, errors = verify(reader, flat, weights["internal"], values)
    chosen = np.stack([choose(margin + expand(v.reshape(2, 256, 8))) for v in values])
    for k in ("no_episode", "no_relation"):
        np.testing.assert_array_equal(chosen[fit.ARMS.index(k)], controls["value"])
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    return {
        "source": np.array(LOCK),
        "names": np.array(fit.ARMS),
        "matrix": torch.stack(matrices).numpy(),
        "losses": np.array(traces),
        "firstGrad": np.array(first),
        "offset": values.numpy(),
        "chosen": chosen,
        "order": batches,
        "ids": ids.numpy(),
        "checkNames": np.array(list(errors)),
        "checks": np.array(list(errors.values())),
        "ordinary": np.array([6, 248320, 0]),
    }, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    fit.hist.train.training.trial.fit.save(doc, times, PATH, TIMES, 1732)
