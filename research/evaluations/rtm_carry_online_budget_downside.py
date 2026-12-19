"""R3381–3387. Penalize realized degradation once more before reducing paths."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_cause_score as base
import torch

fit = base.fit
data = base.data
study = base.study
SEEDS = study.SEEDS
REF = data.root / "rtm-autoresearch-3372-cause-score.json"


def output(seed, folder=data.root):
    return folder / f"rtm-autoresearch-{3383 + SEEDS.index(seed)}-downside.npz"


def loss(alpha, p, delta, y, weight, penalty):
    diff = (p + alpha[..., None] * delta - y).square() - (p - y).square()
    return (weight * (diff + penalty * diff.relu()).sum(-1)).sum(-1).mean()


def batch(d, rows):
    x, b, a = fit.training(d, rows)
    p = d["first"][:5]
    y = np.broadcast_to(d["targets"][:5, None, :, None, :], (5, 2, 256, 1, 64))
    args = tuple(
        torch.tensor(v.reshape(2560, *v.shape[3:]), dtype=torch.float64)
        for v in (p, d["second"][:5] - p, y, d["weight"][:5, :, 0])
    )
    alpha = torch.tensor(
        np.random.default_rng(338101).uniform(size=(2560, 9)), requires_grad=True
    )
    new = loss(alpha, *args, 0.0)
    old = (a * alpha.square() - b * alpha).sum(-1).mean()
    diffs = [float(abs(new - old).detach())]
    g1 = torch.autograd.grad(new, alpha)[0]
    g2 = torch.autograd.grad(old, alpha)[0]
    diffs.append(float((g1 - g2).abs().max()))
    assert max(diffs) < 1e-14
    assert loss(torch.zeros_like(alpha), *args, 1.0).item() == 0.0
    return (x, *args), diffs


def optimize(reader, inputs, kind):
    x, *args = inputs
    w = fit.model.policy.policy.initial(kind).requires_grad_()
    assert w.numel() == (127 if kind == "mlp" else 128)
    opt = torch.optim.Adam([w], lr=0.01)
    losses = []
    for j, group in enumerate(fit.order()):
        opt.zero_grad(set_to_none=True)
        z = fit.model.read(reader, x[group].reshape(-1, 2, 8), w, kind)
        value = loss(fit.ratio(z.reshape(4, 9)), *[v[group] for v in args], 1.0)
        value.backward()
        assert w.grad.isfinite().all()
        opt.step()
        losses.append(value.item())
        if (j + 1) % 160 == 0:
            print(kind, j + 1, flush=True)
    return w.detach().numpy(), np.array(losses)


def run(model, folder):
    assert (
        data.sha(REF)
        == "f4c9ae0682b3a3fbf6681d6a23cccb8eaaac864cc19582693774e1d43c428e6c"
    )
    d, rows, docs = study.prepare()
    inputs, diffs = batch(d, rows)
    print("zero penalty agreement", diffs, flush=True)
    first, second = study.paths(data.root)
    for path, source, doc in zip((first, second), base.SOURCES, docs, strict=True):
        assert data.sha(path) == source
        with np.load(path) as original:
            for k, v in doc.items():
                np.testing.assert_array_equal(v, original[k])
    tests = tuple(torch.from_numpy(f["unique"].reshape(-1, 2, 8)) for f in docs)
    reader = fit.model.net.Reader(model)
    ordinary = reader.base.net.ordinary()
    assert ordinary.shape == (6, 248320)
    with np.load(fit.base.rank.PATH) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
    # Reuse the matched-order driver, swapping only the training objective.
    with (
        patch.object(fit, "train", optimize),
        patch.object(fit, "PATH", first),
        patch.object(study.train.trial.update, "PATH", second),
    ):
        for seed in SEEDS:
            dest = output(seed, folder)
            if dest.exists():
                with np.load(dest) as z:
                    assert tuple(z["inputs"]) == base.SOURCES
                    assert int(z["seed"]) == seed and dest.with_suffix(".json").exists()
                continue
            print("start", seed, flush=True)
            study.train.train(seed, reader, ordinary, inputs, tests, dest)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else data.root)
