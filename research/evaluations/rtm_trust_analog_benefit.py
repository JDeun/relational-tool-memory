"""R1854. Estimate conditional inspection gains with training-only ridge fits."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_analog_allocate_score as prior
import torch

run, fit = prior.run, prior.fit
mem = fit.mem
PATH = mem.data.root / "rtm-autoresearch-1854-benefit.npz"
TIMES = mem.data.root / "rtm-autoresearch-1854-times.json"


def features(joint):
    # Axis 1 is already in received / opposite order. No actual inspection
    # outcomes, answer keys or stage identities are available to this function.
    h, r, before, vh, vr = prior.plan(joint.sum(-2))
    total = joint.sum((0, 1, -2, -1))
    ph = joint[1].sum((0, -2, -1)) / total
    pr = joint[:, 1].sum((0, -2, -1)) / total
    cause = joint.sum((0, 1, -1)) / total[..., None]
    np.testing.assert_allclose(cause.sum(-1), 1.0, atol=1e-12, rtol=0)
    x = np.stack([vh, vr, ph, pr, before, h[1] - h[0], r[1] - r[0]], -1)
    return np.concatenate([x, cause], -1), h, r


def cases(mass, prob, e):
    # H, original reply, stored state, event, cause, tool
    joint = mass.swapaxes(1, 2) * np.stack([1 - prob, prob])[:, None, ..., None, None]
    delivery = np.array([1 - e, e]).reshape(1, 2, 1, 1, 1, 1)
    return tuple(features(j * delivery) for j in (joint, joint[:, ::-1]))


def labels(cases, hit, y):
    x, target = [], []
    for d, (v, h, r) in enumerate(cases):
        history = np.where(hit, h[1], h[0])
        x.append(v)
        target.append((r[d] - y) ** 2 - (history - y) ** 2)
    return np.stack(x), np.stack(target)


def solve(x, y, w):
    assert x.shape == (*w.shape, 11) and y.shape == w.shape
    assert abs(w.sum() - 1) < 1e-12 and w.min() > 0
    a = x.reshape(-1, 11)
    b = y.ravel()
    q = w.ravel()
    mean = q @ a
    sd = np.sqrt(q @ ((a - mean) ** 2))
    sd = np.where(sd > 1e-12, sd, 1)
    z = (a - mean) / sd
    center = q @ b
    gram = z.T @ (q[:, None] * z) + 0.1 * np.eye(11)
    slope = np.linalg.solve(gram, z.T @ (q * (b - center)))
    residual = z @ slope + center - b
    assert abs(q @ residual) < 1e-10
    np.testing.assert_allclose(
        z.T @ (q * residual) + 0.1 * slope, 0.0, atol=1e-10, rtol=0
    )
    return mean, sd, np.r_[center, slope]


def train(ctx, s, prob, hit, y):
    mass = fit.calibrated(ctx, torch.from_numpy(s)).numpy()
    m = np.array([0.5] + [0.5 / 7] * 7)
    data = []
    for e in prior.phase.grade.RATES:
        x, t = labels(cases(mass, prob, e), hit, y)
        w = np.outer([1 - e, e], m)[..., None] / (3 * y.size)
        data.append((x, t, np.broadcast_to(w, t.shape)))
    return solve(*(np.stack(values) for values in zip(*data, strict=True)))


def prepare(path):
    sha = mem.data.seal.sha
    assert sha(fit.PATH) == run.LOCK and sha(mem.PATH) == run.learn.exp.LOCK
    rows, y = mem.inputs()
    pair = rows["train"]
    ctx = fit.context(pair)
    start = perf_counter()
    model = run.run.net.Reader(path)
    times = {"model": perf_counter() - start, "read": {}, "ridge": {}}
    baseline = model.base.net.ordinary()
    with (
        np.load(mem.PATH, allow_pickle=False) as bank,
        np.load(fit.PATH, allow_pickle=False) as old,
    ):
        weights = {k: torch.from_numpy(old[k + "W"]) for k in run.learn.exp.KINDS}
        views, p, pick, hit = run.inputs(
            pair, pair, y, bank["trainIndex"], bank["trainDistance"]
        )
        s, errors = run.run.evaluate(model, views, weights, times["read"])
    assert s.shape == (6, 2, 8, 896, 4)
    doc = {
        "source": np.array(run.LOCK),
        "names": np.array(fit.tilt.ARMS),
        "scores": s,
        "checks": errors,
        "pick": pick,
        "prob": p,
    }
    coeff = []
    for arm, v in zip(fit.tilt.ARMS, s, strict=True):
        start = perf_counter()
        coeff.append(train(ctx, v, p, hit, y))
        times["ridge"][arm] = perf_counter() - start
    for k, a in zip(("mean", "sd", "weights"), zip(*coeff, strict=True), strict=True):
        doc[k] = np.stack(a)
    assert baseline.shape == (6, 248320) and torch.equal(
        baseline, model.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 248320, 0])
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    mem.head.io.save(doc, times, PATH, TIMES, 1854)
