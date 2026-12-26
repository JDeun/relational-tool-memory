"""R4329–4338. Learn how to revise both posterior factors in one read."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_retreat as base
import rtm_carry_online_budget_untied as untied
import torch

dual = base.dual
ROOT = dual.train.ROOT
REGISTER = "617fd36b3464480c11f0d8c1394115401e392228"
TIMES = ROOT / "rtm-autoresearch-4338-posterior-times.json"


def output(seed):
    return (
        ROOT / f"rtm-autoresearch-{4329 + dual.train.SEEDS.index(seed)}-posterior.npz"
    )


def alt(arm, seed):
    assert arm == "posterior"
    return (
        ROOT
        / f"rtm-autoresearch-{4334 + dual.train.SEEDS.index(seed)}-posterior-direct.npz"
    )


def factors(z):
    u = dual.fit.ratio(z[..., 0])
    v = base.ratio(z[..., 1])
    return torch.stack([u, v, u * v], -1)


def packed(b, c, m):
    return ((c * m[..., None, :]).sum(-1) * m - b * m).sum()


def coefficients(a, q, ab, ba, w, y, u, v, seed):
    # Aa, Bb, Ab, Ba. The cross term is not a separately adjustable prediction.
    pre = np.arange(64) < u[:, None, None]
    assert all(not np.where(pre, z - a, 0).any() for z in (q, ab, ba))
    x = ba - a
    t = ab - a
    f = q - ba - ab + a
    vec = np.stack([x, t, f], -1)
    late = (v > u)[:, None] & (np.arange(64) >= v[:, None])
    b = np.empty((256, 2, 9, 3))
    c = np.empty((256, 2, 9, 3, 3))
    for j, mask in enumerate((~late, late)):
        mass = w[..., None] * mask[:, None]
        b[:, j] = 2 * np.einsum("hpk,hpki->hpi", mass * (y[:, None] - a), vec)
        c[:, j] = np.einsum("hpk,hpki,hpkj->hpij", mass, vec, vec)
    np.testing.assert_allclose(c, c.swapaxes(-1, -2), rtol=0, atol=1e-14)
    for left, right, ref in [
        (0, 0, a),
        (0, 1, ab),
        (1, 0, ba),
        (1, 1, q),
        (0.8, 1, ab + 0.8 * (q - ab)),
    ]:
        val = a + vec @ np.array([left, right, left * right])
        np.testing.assert_allclose(val, ref, atol=1e-15, rtol=0)

    z = torch.tensor(
        np.random.default_rng(seed).normal(size=(256, 2, 9, 2)), requires_grad=True
    )
    pred = factors(z)
    compact = packed(torch.from_numpy(b), torch.from_numpy(c), pred)
    early, after = pred.unbind(1)
    selected = torch.where(
        torch.from_numpy(late[:, None, :, None]), after[:, :, None], early[:, :, None]
    )
    cause, within = selected[..., :2].unbind(-1)
    first, second, inside, outside = map(torch.from_numpy, (a, q, ab, ba))
    current = (1 - cause) * ((1 - within) * first + within * inside) + cause * (
        (1 - within) * outside + within * second
    )
    target = torch.from_numpy(y[:, None]).to(first.dtype)
    direct = (
        torch.from_numpy(w[..., None])
        * ((target - current).square() - (target - first).square())
    ).sum()
    g = torch.autograd.grad(compact, z, retain_graph=True)[0]
    h = torch.autograd.grad(direct, z)[0]
    torch.testing.assert_close(compact, direct, atol=1e-12, rtol=0)
    torch.testing.assert_close(g, h, atol=1e-14, rtol=0)
    return b, c, [float(abs(compact - direct).detach()), float((g - h).abs().max())]


def grid(b, c):
    values = np.arange(101) / 100
    u, v = np.meshgrid(values, values, indexing="ij")
    m = np.stack([u, v, u * v], -1)
    linear = b.reshape(-1, 3).sum(0)
    square = c.reshape(-1, 3, 3).sum(0)
    loss = np.einsum("...i,ij,...j->...", m, square, m) - m @ linear
    k = np.unravel_index(loss.argmin(), loss.shape)
    for pair in [k, (0, 0), (100, 100), (80, 100), (23, 71)]:
        true = packed(
            torch.from_numpy(b), torch.from_numpy(c), torch.from_numpy(m[pair])
        )
        assert abs(float(true) - loss[pair]) < 1e-11
    assert loss[k] <= loss[80, 100] and loss[k] <= 0
    return {
        "pair": m[k][:2].tolist(),
        "minimum": float(loss[k]),
        "fixed": float(loss[80, 100]),
        "linear": linear.tolist(),
        "quadratic": square.tolist(),
    }


def material():
    (x, keep, _, _), locks, features = base.prior.prepare()
    d, _ = dual.fit.inputs()
    linear = []
    square = []
    audit = []
    for i in range(5):
        u = d["arrival"][i]
        v = d["nextStep"][i]
        src = dual.base.calibration.past.output(i)
        assert dual.model.sha(src) == locks[i]
        with np.load(src) as f:
            both = np.where(
                np.arange(64) >= u[None, None, :, None, None], f["cross"], 0.0
            )
        for t in range(2):
            b, c, check = coefficients(
                d["first"][i, t],
                d["second"][i, t],
                both[0, t],
                both[1, t],
                d["weight"][i, t, 0],
                d["targets"][i],
                u,
                v,
                432901 + 2 * i + t,
            )
            linear.append(b)
            square.append(c)
            audit.append(check)
    b, c = map(np.concatenate, (linear, square))
    assert not b[~keep.numpy()].any() and not c[~keep.numpy()].any()
    assert int(keep.sum()) * 9 == 32742 and len(features["x"]) == 6971
    return ((x, keep, torch.from_numpy(b), torch.from_numpy(c)), locks, features), {
        "grid": grid(b, c),
        "maxError": np.max(audit, axis=0).tolist(),
    }


def prepare():
    return material()[0]


def loss(reader, items, kind, w, group):
    x, keep, b, c = items
    mask = keep[group]
    rows = x[group][mask].reshape(-1, 2, 8)
    m = factors(dual.read(reader, rows, w, kind)).reshape(-1, 9, 3)
    return packed(b[group][mask], c[group][mask], m) / len(group), len(rows)


def independent():
    timing = {}
    task = SimpleNamespace(prepare=prepare, output=output)
    with (
        patch.object(untied, "path", alt),
        patch.object(untied.base.base, "loss", loss),
    ):
        untied.fit("posterior", task, timing)
    if not TIMES.exists():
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
