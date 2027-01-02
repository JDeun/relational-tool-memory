"""R1748. Learn how to distribute three immediate verifications per history."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_cause_allowance as plan
import torch

reader, early = plan.reader, plan.early
fit = reader.fit
net = fit.net
LOCK = "a653d08d15c44d5fbb8815740c6520daa879364fe00902019a531cd228ce02e9"
PATH = reader.root / "rtm-autoresearch-1748-three.npz"
TIMES = reader.root / "rtm-autoresearch-1748-times.json"
NAMES = fit.fit.ARMS + ("transferred",)


def features(data, cuts):
    x, _ = fit.features(data, reader.limits())
    margins = np.zeros((x.shape[1], 256, 8, 3))
    for t, v in enumerate(early.opportunities(data)):
        a, e = v[..., 0], v[..., 1]
        for m, price in enumerate(cuts[t][1:4]):
            b = (1 - e) * price[0, :, 0] + e * price[1, :, 0]
            assert b.min() >= -1e-12
            val = (a - b) / (a + b + 1e-9)
            margins[:, :, t, m] = val[early.BITS[:, t], :, early.PREFIX[:, t]].T
    return x, torch.from_numpy(margins)


def chances(m):
    k = m.shape[-1]
    start = m.new_zeros((*m.shape[:-2], k))
    start[..., -1] = 1
    left = start
    take = []
    steps = m.shape[-2]
    for t in range(steps):
        p = torch.sigmoid(4 * m[..., t, :])
        force = torch.arange(1, k + 1) >= steps - t
        used = left * torch.where(force, 1.0, p)
        take.append(used.sum(-1))
        left = left - used + torch.nn.functional.pad(used[..., 1:], (0, 1))
    return torch.stack(take, -1)


def choose(margins, offset):
    decision = (margins + fit.expand(offset).unsqueeze(-1)).numpy()
    left = np.full(decision.shape[:2], 3, int)
    mask = np.zeros(left.shape, np.uint8)
    for t in range(8):
        val = np.take_along_axis(
            decision[:, :, t], np.maximum(0, left - 1)[..., None], axis=2
        )[..., 0]
        yes = (left == 8 - t) | ((left > 0) & (val >= 0))
        left -= yes
        mask |= yes.astype(np.uint8) << t
        prefix = mask.reshape(len(mask), 2 ** (t + 1), -1)
        assert (prefix == prefix[..., :1]).all()
    assert not left.any()
    return mask


def train(model, kind, x, margin, gain, order):
    w = net.initial().requires_grad_()
    opt = torch.optim.Adam([w], lr=0.01)
    trace = []
    start = perf_counter()
    mass = torch.from_numpy(early.MASS)
    for i, idx in enumerate(order):
        opt.zero_grad(set_to_none=True)
        s = fit.fit.response(model, x[:, idx].reshape(-1, 16), w, kind).reshape(2, 4, 8)
        if i == 0:
            assert s.detach().abs().max() <= 1e-10
        prob = chances(margin[idx] + fit.expand(s).unsqueeze(-1))
        assert abs(prob.detach().sum(-1) - 3).max() < 1e-12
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


def held():
    assert reader.sha(plan.PATH) == LOCK and reader.sha(reader.PATH) == plan.FROZEN
    _, data = reader.inputs()
    cuts = plan.plan(early.opportunities(early.read(True)))
    x, m = features(data, cuts)
    with np.load(plan.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(
            f["prices"], np.concatenate([v for cut in cuts for v in cut[1:]], 1)
        )
        base = f["mask"][3, 0]
    np.testing.assert_array_equal(choose(m, torch.zeros((2, 256, 8))), base)
    with np.load(reader.PATH, allow_pickle=False) as f:
        assert str(f["weights"]) == reader.WEIGHTS
        old = torch.from_numpy(f["offset"][0])
    return x, m, base, old


def prepare(path):
    trainset = early.read(True)
    cuts = plan.plan(early.opportunities(trainset))
    x, m = features(trainset, cuts)
    _, y, _ = net.base.training()
    gain = torch.from_numpy(fit.study.paths(trainset, y.numpy().reshape(128, 64))[2])
    batches = fit.order()
    rows, margin, base, old = held()
    start = perf_counter()
    model = net.Reader(path)
    times = {"model": perf_counter() - start}
    before = model.base.net.ordinary()
    trained = [train(model, k, x, m, gain, batches) for k in net.KINDS]
    matrices, traces, first, elapsed = zip(*trained, strict=True)
    weights = dict(zip(net.KINDS, matrices, strict=True))
    times["fit"] = dict(zip(net.KINDS, elapsed, strict=True))
    flat = rows.reshape(2, -1, 16)
    values, times["read"] = fit.fit.infer(model, flat, weights)
    ids, errors = fit.verify(model, flat, weights["internal"], values)
    values = torch.cat([values, old[None]])
    chosen = np.stack([choose(margin, v.reshape(2, 256, 8)) for v in values])
    for k in ("no_episode", "no_relation"):
        np.testing.assert_array_equal(chosen[NAMES.index(k)], base)
    assert before.shape == (6, 248320) and torch.equal(
        before, model.base.net.ordinary()
    )
    return {
        "source": np.array(LOCK),
        "names": np.array(NAMES),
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
    fit.fit.hist.train.training.trial.fit.save(doc, times, PATH, TIMES, 1748)
