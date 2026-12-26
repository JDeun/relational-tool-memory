"""R4453-4462. Learn a correction to two fitted discounts on the routed axis."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_posterior_route as route
import torch

prior = route.prior.train
dual = route.dual
untied = prior.untied
ROOT = prior.ROOT
REGISTER = "568a9ec2a2afa269339981f37cb7d6db2605a22f"
TIMES = ROOT / "rtm-autoresearch-4462-routed-times.json"


def output(seed):
    return ROOT / f"rtm-autoresearch-{4453 + dual.train.SEEDS.index(seed)}-routed.npz"


def alt(arm, seed):
    assert arm == "routed"
    return (
        ROOT
        / f"rtm-autoresearch-{4458 + dual.train.SEEDS.index(seed)}-routed-direct.npz"
    )


def correction(z, base):
    s = z.tanh()
    return s * torch.where(z >= 0, 1 - base, base)


def loss(reader, items, kind, w, group):
    x, keep, b, c, base = items
    live = keep[group]
    rows = x[group][live].reshape(-1, 2, 8)
    delta = correction(dual.read(reader, rows, w, kind), base).reshape(-1, 9, 2)
    return ((c[group][live] * delta - b[group][live]) * delta).sum() / len(group), len(
        rows
    )


def prepare():
    return material()[0]


def material():
    (x, keep, _, _), locks, features = prior.prior.base.prior.prepare()
    data, _ = dual.fit.inputs()
    params = route.fit()
    base = torch.tensor([r["fraction"] for r in params], dtype=torch.float64)
    audit = []
    bs = []
    cs = []
    for i in range(5):
        u = data["arrival"][i]
        v = data["nextStep"][i]
        late = (v > u)[:, None] & (np.arange(64) >= v[:, None])
        with np.load(dual.base.calibration.past.output(i)) as f:
            ab, ba = np.where(
                np.arange(64) >= u[None, None, :, None, None], f["cross"], 0.0
            )
        for t in range(2):
            a = data["first"][i, t]
            q = data["second"][i, t]
            w = data["weight"][i, t, 0]
            gate = route.conflict(a, q, ab[t], ba[t])
            s = np.where(gate, ab[t], ba[t])
            h, j, k = np.where((s != q) & (w[..., None] > 0))
            stage = late[h, k].astype(int)
            cat = (~gate[h, j, k]).astype(int)
            index = h, stage, j, cat
            d = s[h, j, k] - q[h, j, k]
            mass = w[h, j]
            y = data["targets"][i, h, k]
            original = q[h, j, k] + d * base.numpy()[cat]
            b = np.zeros((256, 2, 9, 2))
            c = np.zeros_like(b)
            np.add.at(b, index, 2 * mass * (y - original) * d)
            np.add.at(c, index, mass * d * d)
            z = torch.tensor(
                np.random.default_rng(445301 + 2 * i + t).normal(size=b.shape),
                requires_grad=True,
            )
            adjust = correction(z, base)
            compact = (
                (torch.from_numpy(c) * adjust - torch.from_numpy(b)) * adjust
            ).sum()
            frac = (base + adjust)[index]
            assert frac.min() >= 0 and frac.max() <= 1
            pred = (1 - frac) * torch.from_numpy(q[h, j, k]) + frac * torch.from_numpy(
                s[h, j, k]
            )
            raw = (
                torch.from_numpy(mass)
                * (
                    (pred - torch.from_numpy(y).double()).square()
                    - torch.from_numpy((y - original) ** 2)
                )
            ).sum()
            g = torch.autograd.grad(raw, z, retain_graph=True)[0]
            fgrad = torch.autograd.grad(compact, z)[0]
            audit.append(
                [float(abs(raw - compact).detach()), float((g - fgrad).abs().max())]
            )
            bs.append(b)
            cs.append(c)
    b, c = map(np.concatenate, (bs, cs))
    for j, r in enumerate(params):
        assert abs(c[..., j].sum() - r["den"]) < 1e-12
        assert abs(b[..., j].sum() - 2 * (r["num"] - r["fraction"] * r["den"])) < 1e-12
    assert not b[~keep.numpy()].any() and not c[~keep.numpy()].any()
    assert np.max(audit) < 1e-12
    return (
        (x, keep, torch.from_numpy(b), torch.from_numpy(c), base),
        locks,
        features,
    ), {"fit": params, "maxError": np.max(audit, 0).tolist()}


def independent():
    timing = {}
    task = SimpleNamespace(prepare=prepare, output=output)
    with (
        patch.object(untied, "path", alt),
        patch.object(untied.base.base, "loss", loss),
    ):
        untied.fit("routed", task, timing)
    with TIMES.open("x") as f:
        print(json.dumps(timing, indent=2, sort_keys=True, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "--check":
        z = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        base = torch.tensor([0.0, 0.4], dtype=z.dtype)
        assert (torch.autograd.grad(correction(z, base).sum(), z)[0] == 1 - base).all()
        print(json.dumps(material()[1], sort_keys=True, indent=2, allow_nan=False))
    elif sys.argv[1] == "--independent":
        independent()
    else:
        with (
            patch.object(dual, "prepare", prepare),
            patch.object(dual, "loss", loss),
            patch.object(dual, "output", output),
        ):
            dual.run(sys.argv[1])
