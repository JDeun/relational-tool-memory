"""R2513–2518. Hindsight bounds on a shared monotone recovery policy."""

import json
import sys
from contextlib import redirect_stdout
from itertools import combinations

import numpy as np
import rtm_carry_online_current_trust_recovery_gate as gate
import torch

cf = gate.cf
train = gate.train
score = gate.score
CENTER = "d95a31286e87425bb370367daea9e6de79e2c3eac8add25e45b06d8278942960"
SOURCE = "bdd879a8947b7faecbae9e4b991de53b26c8f63def63a12a44cde7a83ca10f79"
KINDS = ("fixed", "increasing", "decreasing", "unrestricted")


def solve(a, kind):
    bins, levels = a.shape
    if kind == "fixed":
        return np.full(bins, a.sum(0).argmax())
    if kind == "unrestricted":
        return a.argmax(1)
    if kind == "decreasing":
        return solve(a[::-1], "increasing")[::-1]
    assert kind == "increasing"
    value = a[0].copy()
    pointers = []
    ix = np.arange(levels)
    for reward in a[1:]:
        best = np.maximum.accumulate(value)
        pointers.append(np.maximum.accumulate(np.where(best == value, ix, 0)))
        value = reward + best
    path = [value.argmax()]
    for p in reversed(pointers):
        path.append(p[path[-1]])
    result = np.array(path[::-1])
    assert (np.diff(result) >= 0).all()
    return result


def objectives():
    eye = np.eye(4)
    return np.unique(
        np.array(
            [
                *eye,
                np.full(4, 0.25),
                *[
                    t * eye[i] + (1 - t) * eye[j]
                    for i, j in combinations(range(4), 2)
                    for t in np.linspace(0, 1, 101)
                ],
            ]
        ),
        axis=0,
    )


def analyze(gains, correction, kind):
    axes = objectives()
    paths = np.stack([solve(np.einsum("i,ijk->jk", w, gains), kind) for w in axes])
    values = gains[:, np.arange(gains.shape[1]), paths].sum(-1).T
    upper = (axes * values).sum(1)
    extended = upper + axes @ correction
    worst = values.min(1)
    j = int(worst.argmax())
    assert worst[j] <= upper.min() + 1e-12 and extended.min() + 1e-12 >= upper.min()
    return {
        "single": values.max(0).tolist(),
        "lower": float(worst[j]),
        "path": paths[j].tolist(),
        "witness": values[j].tolist(),
        "upper": float(upper.min()),
        "dual": axes[upper.argmin()].tolist(),
        "continuous": float(extended.min()),
        "continuousDual": axes[extended.argmin()].tolist(),
        "excluded": bool(extended.min() < -1e-12),
    }


def bound(d, logit, weight):
    return 0.005 * 0.5 * float((weight * abs(d * logit)).sum())


def table(b, f, y, z, x, common, v, t, mask, risk):
    key = np.minimum((10 * z).astype(int), 9).ravel()
    offset = np.sum(x * (t[0] + common @ t[1:]), axis=-1)
    slope = np.sum(x * ((v - common) @ t[1:])[..., None, :], axis=-1)
    w = mask[:, None, :] * train.W[None, :, None] / mask.sum()
    d = f - b
    correction = bound(d, slope, w)
    grid = []
    for a in np.linspace(0.0, 1.0, 101):
        p = b + d / (1 + np.exp(-offset - a * slope))
        grid.append(np.bincount(key, weights=(w * (p - y) ** 2).ravel(), minlength=10))
    losses = np.stack(grid, axis=1)
    for j, k in [(0, "pooled"), (-1, "individual")]:
        np.testing.assert_allclose(losses[:, j].sum(), risk[k], atol=1e-12, rtol=0)
    baseline = min(risk, key=risk.get)
    mass = np.bincount(key, weights=np.broadcast_to(w, d.shape).ravel(), minlength=10)
    np.testing.assert_allclose(mass.sum(), 1.0, atol=1e-12, rtol=0)
    return mass[:, None] * risk[baseline] - losses, {
        "best": baseline,
        "risk": risk[baseline],
        "correction": correction,
        "mass": mass.tolist(),
    }


def report(replay):
    raw, theta, weights, _ = gate.joint.verify(cf.SOURCE)
    ref_path = train.PATH.with_name("rtm-autoresearch-2512-gate.json")
    assert gate.centers.model.sha(ref_path) == SOURCE
    ref = json.loads(ref_path.read_text())
    ctx = gate.joint.old.score.test.prepare(replay)
    z, c, _ = gate.load(CENTER, ctx)
    y = score.trial.review.previous.score.prior.prev.source.direct.load()[3].reshape(
        384, 1, 64
    )
    early = ctx[4]["internal"]
    data = []
    details = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, _ = gate.forecasts(replay, ctx, stop, raw, theta, weights, z, c)
        assert set(pred) == {"none", "internal", *gate.MAIN}
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        feat, _, _, b, f = gate.prev.inputs(replay, ctx, stop)
        x = gate.prev.fit.features(feat, f - b, True)
        v = np.tanh(raw["internal"][(*np.indices(stop.shape), stop)])
        for phase in score.TARGET:
            mask = masks[phase]
            risk = {k: float(a[mask].mean()) for k, a in zip(pred, loss, strict=True)}
            if phase == "all":
                for k, a in risk.items():
                    assert abs(a - ref["profiles"][name]["brier"][k]) < 1e-13
            for k in gate.MAIN:
                g = ref["rows"][f"{name}/{k}/{phase}"]["mean"]
                assert abs(risk[k] - risk["internal"] - g) < 1e-13
            gains, record = table(
                b,
                f,
                y,
                z,
                x,
                c["internal"],
                v,
                theta["internal"],
                mask.reshape(384, 64),
                risk,
            )
            details[f"{name}/{phase}"] = record
            data.append(gains)
    correction = np.array([a["correction"] for a in details.values()])
    results = {k: analyze(np.stack(data), correction, k) for k in KINDS}
    for a, b in (
        ("fixed", "increasing"),
        ("fixed", "decreasing"),
        ("increasing", "unrestricted"),
        ("decreasing", "unrestricted"),
    ):
        for key in ("upper", "continuous", "single"):
            assert np.all(
                np.array(results[a][key]) <= np.array(results[b][key]) + 1e-12
            )
    return {
        "run": 2518,
        "hindsight": True,
        "source": SOURCE,
        "order": list(details),
        "details": details,
        "objectives": len(objectives()),
        "results": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay())
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
