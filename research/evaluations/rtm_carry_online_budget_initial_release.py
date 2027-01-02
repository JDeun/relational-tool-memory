"""R4593–4602. Learn how far to depart from a cross-fitted initial trust limit."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_initial_limit_score as old
import torch

fit = old.fit
dual = fit.dual
base = fit.exposure.base
untied = old.untied
ROOT = fit.ROOT
REGISTER = "bb88efdcd4560c15c1d1f9c7e47eab0b6a0db12d"
TIMES = ROOT / "rtm-autoresearch-4602-release-times.json"


def output(seed):
    return ROOT / f"rtm-autoresearch-{4593 + dual.train.SEEDS.index(seed)}-release.npz"


def alt(arm, seed):
    assert arm == "release"
    return (
        ROOT
        / f"rtm-autoresearch-{4598 + dual.train.SEEDS.index(seed)}-release-direct.npz"
    )


def samples(data, i, t, ab, ba):
    u = data["arrival"][i]
    v = data["nextStep"][i]
    a, b = data["first"][i, t], data["second"][i, t]
    w = data["weight"][i, t, 0]
    live = np.arange(64) >= u[:, None, None]
    d, early, key = fit.cells(a, b, np.where(live, ab, a), np.where(live, ba, a), u, v)
    h, p, k = np.where((d != 0) & (w[..., None] > 0))
    assert (k >= u[h]).all()
    late = (v[h] > u[h]) & (k >= v[h])
    np.testing.assert_array_equal(~late, early[h, 0, k])
    age = k - np.where(late, v[h], u[h])
    delta = d[h, p, k]
    cell = 2 * (age + 64 * late) + (delta > 0)
    return (
        h,
        p,
        late,
        cell,
        key[h, p, k],
        w[h, p],
        delta,
        data["targets"][i, h, k] - a[h, p, k],
    )


def coefficients(rows, table, cap, seed):
    h, p, late, cell, key, w, d, e = rows
    m = np.minimum(table[cell], np.where(late, 1.0, cap[key]))
    assert ((0 <= m) & (m <= 1)).all()
    ix = (h, late.astype(int), p, (d < 0).astype(int))
    shape = (256, 2, 9, 2)
    b = np.zeros((*shape, 2))
    c = np.zeros_like(b)
    for j, scale in enumerate((m, 1 - m)):
        move = d * scale
        np.add.at(b[..., j], ix, 2 * w * move * (e - m * d))
        np.add.at(c[..., j], ix, w * move**2)
    z = torch.tensor(np.random.default_rng(seed).normal(size=shape), requires_grad=True)
    s = z.tanh()
    parts = torch.stack([s.clamp_max(0), s.clamp_min(0)], -1)
    compact = ((torch.from_numpy(c) * parts - torch.from_numpy(b)) * parts).sum()
    target, x, mass, start = map(torch.from_numpy, (e, d, w, m))
    signal = s[ix]
    rate = (1 - abs(signal)) * start + signal.clamp_min(0)
    raw = (mass * ((target - x * rate).square() - (target - x * start).square())).sum()
    g = torch.autograd.grad(compact, z, retain_graph=True)[0]
    j = torch.autograd.grad(raw, z)[0]
    errs = [float(abs(raw - compact).detach()), float((g - j).abs().max())]
    assert max(errs) < 1e-12
    return b, c, errs, int((m < table[cell]).sum())


def material():
    (x, keep, b, c), locks, features = base.prepare()
    data, _ = dual.fit.inputs()
    assert old.sha(fit.PATH) == old.HASHES["4577-initial-limits"]
    registered = json.loads(fit.PATH.read_text())
    assert old.sha(base.cross.PATH) == base.LOCK
    tables = json.loads(base.cross.PATH.read_text())["folds"]
    n = np.zeros((1280, 24))
    den = np.zeros_like(n)
    parts = []
    for i in range(5):
        path = dual.base.calibration.past.output(i)
        assert old.sha(path) == locks[i]
        with np.load(path) as f:
            ab, ba = f["cross"]
        for t in range(2):
            rows = samples(data, i, t, ab[t], ba[t])
            h, _, late, _, key, w, d, e = rows
            ix = (256 * i + h[~late], key[~late])
            np.add.at(n, ix, (w * d * e)[~late])
            np.add.at(den, ix, (w * d * d)[~late])
            parts.append(rows)
    np.testing.assert_array_equal(fit.bounds(n, den)[0], registered["cap"])
    bs, cs, errs, record = [], [], [], []
    for i, fold in enumerate(tables):
        use = np.arange(1280) // 256 != i
        assert use.sum() == 1024 and fold["excluded"] == i
        assert fold["training"] == [k for k in range(5) if k != i]
        cap = fit.bounds(n[use], den[use])[0]
        table = np.array(fold["beta"])
        hits = 0
        for t in range(2):
            j = 2 * i + t
            lin, sq, err, limited = coefficients(parts[j], table, cap, 459301 + j)
            bs.append(lin)
            cs.append(sq)
            errs.append(err)
            hits += limited
            l0, q0, _, _ = coefficients(parts[j], table, np.ones_like(cap), 459321 + j)
            for test, saved in [(l0, b), (q0, c)]:
                np.testing.assert_allclose(
                    test, saved.numpy()[256 * j : 256 * j + 256], atol=1e-13, rtol=0
                )
        record.append({"excluded": i, "cap": cap.tolist(), "limited": hits})
    linear, quad = [torch.from_numpy(np.concatenate(a)) for a in (bs, cs)]
    assert not linear[~keep].any() and not quad[~keep].any()
    assert not torch.equal(linear, b) and int(keep.sum()) * 9 == 32742
    return ((x, keep, linear, quad), locks, features), {
        "folds": record,
        "maxError": np.max(errs, 0).tolist(),
    }


def prepare():
    return material()[0]


def independent():
    timing = {}
    task = SimpleNamespace(prepare=prepare, output=output)
    with (
        patch.object(untied, "path", alt),
        patch.object(untied.base.base, "loss", base.loss),
    ):
        untied.fit("release", task, timing)
    with TIMES.open("x") as f:
        print(json.dumps(timing, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    if sys.argv[1] == "--check":
        print(json.dumps(material()[1], indent=2, sort_keys=True, allow_nan=False))
    elif sys.argv[1] == "--independent":
        independent()
    else:
        with (
            patch.object(dual, "prepare", prepare),
            patch.object(dual, "loss", base.loss),
            patch.object(dual, "output", output),
        ):
            dual.run(sys.argv[1])
