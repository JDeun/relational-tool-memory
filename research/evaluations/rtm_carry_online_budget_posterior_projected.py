"""R4401-4410. Jointly remove common linear rewards from selective revision."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_posterior_selective as prior
import torch

dual = prior.dual
untied = prior.untied
ROOT = prior.ROOT
REGISTER = "c15b65ca8ba878cbdf1f428639ae84adec0edd5b"
TIMES = ROOT / "rtm-autoresearch-4410-projected-times.json"
T = np.array([[-1.0, 0, 0], [0, -1.0, 0], [-1.0, -1.0, 1.0]])
loss = prior.loss


def output(seed):
    return (
        ROOT / f"rtm-autoresearch-{4401 + dual.train.SEEDS.index(seed)}-projected.npz"
    )


def alt(arm, seed):
    assert arm == "projected"
    return (
        ROOT
        / f"rtm-autoresearch-{4406 + dual.train.SEEDS.index(seed)}-projected-direct.npz"
    )


def project(b, c, valid):
    # [u,v,uv] = 1 + T [1-u,1-v,(1-u)(1-v)] and T is its own inverse.
    np.testing.assert_array_equal(T @ T, np.eye(3))
    h = np.arange(256)
    key = 2 * (h // 32) + valid
    quad = T.T @ c @ T
    lin = (b - 2 * c.sum(-1)) @ T

    def total(x):
        out = np.zeros((16, *x.shape[1:]))
        np.add.at(out, key, x)
        return out

    gram = total(quad)
    rhs = total(lin)
    sval = np.linalg.svd(gram, compute_uv=False)
    ranks = (sval > 1e-12 * sval[..., :1]).sum(-1)
    coef = (np.linalg.pinv(gram, rcond=1e-12) @ rhs[..., None])[..., 0]
    g = coef[key]
    centered = lin - (quad @ g[..., None])[..., 0]
    new = 2 * c.sum(-1) + centered @ T
    assert not new[~c.any((-1, -2))].any()
    # Also transform the coefficient of the residual directly in update coordinates.
    np.testing.assert_allclose(
        new, b - (c @ T @ g[..., None])[..., 0], atol=1e-13, rtol=1e-12
    )
    return (
        new,
        g,
        np.bincount(ranks.ravel(), minlength=4),
        [abs(total(centered)).max(), abs(lin).sum(), abs(centered).sum()],
    )


def audit(data, i, t, ab, ba, b, c, g, seed):
    a = data["first"][i, t]
    q = data["second"][i, t]
    u = data["arrival"][i]
    v = data["nextStep"][i]
    late = (v > u)[:, None] & (np.arange(64) >= v[:, None])
    h, j, k = np.where(
        ((a != q) | (a != ab) | (a != ba)) & (data["weight"][i, t, 0, ..., None] > 0)
    )
    stage = late[h, k].astype(int)
    x = np.stack([ab - q, ba - q, (a - ba) - (ab - q)], -1)[h, j, k]
    e = data["targets"][i, h, k] - q[h, j, k]
    w = data["weight"][i, t, 0, h, j]
    residual = e - (g[h, stage, j] * x).sum(-1) / 2
    z = torch.tensor(
        np.random.default_rng(seed).normal(size=(256, 2, 9, 2)), requires_grad=True
    )
    m = prior.factors(z)
    args = torch.from_numpy(b), torch.from_numpy(c)
    packed = prior.prior.packed
    compact = packed(*args, m) - packed(*args, torch.ones_like(m))
    left, right = m[h, stage, j, :2].unbind(-1)
    first, inside, outside, full = [
        torch.from_numpy(arr[h, j, k]) for arr in (a, ab, ba, q)
    ]
    shift = (
        (1 - left) * ((1 - right) * first + right * inside)
        + left * ((1 - right) * outside + right * full)
        - full
    )
    raw = (torch.from_numpy(w) * shift * (shift - 2 * torch.from_numpy(residual))).sum()
    grad = torch.autograd.grad(raw, z, retain_graph=True)[0]
    other = torch.autograd.grad(compact, z)[0]
    check = [float(abs(compact - raw).detach()), float((grad - other).abs().max())]
    assert check[0] < 1e-11 and check[1] < 1e-12, check
    return check


def material():
    ((x, keep, b, c), locks, features), info = prior.material()
    old = dual.base.batch_key((x, keep, b, c))
    data, _ = dual.fit.inputs()
    linear = []
    stats = []
    counts = []
    checks = []
    for i in range(5):
        u = data["arrival"][i]
        v = data["nextStep"][i]
        with np.load(dual.base.calibration.past.output(i)) as f:
            both = np.where(
                np.arange(64) >= u[None, None, :, None, None], f["cross"], 0.0
            )
        for t in range(2):
            sl = slice(256 * (2 * i + t), 256 * (2 * i + t + 1))
            np.testing.assert_array_equal(keep[sl, 1].numpy(), v > u)
            quad = c[sl].numpy()
            new, g, count, stat = project(b[sl].numpy(), quad, v > u)
            checks.append(
                audit(
                    data, i, t, both[0, t], both[1, t], new, quad, g, 440101 + 2 * i + t
                )
            )
            linear.append(new)
            counts.append(count)
            stats.append(stat)
    new = torch.from_numpy(np.concatenate(linear))
    assert not new[~keep].any()
    batch = x, keep, new, c
    current = dual.base.batch_key(batch)
    assert [k for k in range(4) if old[k] != current[k]] == [2]
    for seed in dual.train.SEEDS:
        with np.load(prior.output(seed)) as f:
            np.testing.assert_array_equal(f["batch"], old)
            np.testing.assert_array_equal(f["training"], locks)
    summary = {
        "rankCounts": np.sum(counts, 0).tolist(),
        "maxGroupResidual": float(np.max(stats, 0)[0]),
        "absBeforeAfter": np.sum(stats, 0)[1:].tolist(),
        "maxLossGradient": np.max(checks, 0).tolist(),
    }
    assert summary["maxGroupResidual"] < 1e-8, summary
    return (batch, locks, features), {**info, "projection": summary}


def prepare():
    return material()[0]


def independent():
    timing = {}
    task = SimpleNamespace(prepare=prepare, output=output)
    with (
        patch.object(untied, "path", alt),
        patch.object(untied.base.base, "loss", loss),
    ):
        untied.fit("projected", task, timing)
    with TIMES.open("x") as f:
        print(json.dumps(timing, indent=2, sort_keys=True, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "--check":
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
