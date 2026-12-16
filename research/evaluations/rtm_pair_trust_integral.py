"""R897. Marginalize all 8840 notice histories for each of 384 signed environments."""

import numpy as np
import rtm_pair_resample as resample
import rtm_pair_trust_restore as restore
import torch

trial, b = restore.trial, restore.b
periods = trial.periods


def distribution():
    law = 0.5 * np.einsum("wj,bwt->jbt", periods.JOINT, resample.LIKELIHOOD)
    assert law.shape == (65 * 17, 8, 2) and (law > 0).all()
    np.testing.assert_allclose(law.sum((0, 1)), 1, atol=1e-12, rtol=0)
    explicit = np.zeros_like(law)
    for old in (0, 1):
        for now in (0, 1):
            weight = 0.5 * (0.75 if old == now else 0.25)
            history = np.outer(periods.PAST[old], periods.CURRENT[now]).ravel()
            explicit += weight * history[:, None, None] * resample.LIKELIHOOD[:, now]
    np.testing.assert_allclose(explicit, law, atol=1e-15, rtol=1e-12)
    return law.reshape(8840, 2)


def unnoticed(x):
    source, _ = trial.published()
    old = b.fresh.read(trial.ROOT / "rtm-autoresearch-868-inputs.json.gz")
    raw = np.asarray([r["x"] for r in old["sets"][4:]]).reshape(256, 8, 16)
    blocks = [periods.marginal(raw[..., :8], 0)]
    w = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    g = np.arange(32)
    for i, v in enumerate(trial.inputs.VERSIONS, 4):
        data = source["entries"][str(v)]["data"]
        with trial.blind.active(v):
            p = trial.blind.rep.base.pilot.build(w, data["groups"])[0, :, :, :8]
            flags = trial.signed.study.check.receipts(
                trial.signed.study.probe, {"data": data}
            )
        h, a = (g + i) % 4, (g // 4 + i) % 2
        row = trial.signed.trial.update.encode(p[g, h], flags[g, h, None, :])[
            g, :, a, 1
        ]
        blocks.append(periods.marginal(row[..., :8], 0))
    mass = np.concatenate(blocks)
    archive = b.fresh.read(trial.ROOT / "rtm-autoresearch-877-manifest.json.gz")
    draws = archive["draws"][128:]
    for v in trial.inputs.VERSIONS:
        draws.extend(source["entries"][str(v)]["observation"]["histories"])
    reported = np.stack(
        [periods.states(m, *d["observed"]) for m, d in zip(mass, draws, strict=True)]
    )
    err = float(np.max(np.abs(reported - x.reshape(384, 8, 16))))
    assert err <= 1e-12
    return mass[..., 1, :].sum(-1), err


def original(x):
    values, err = unnoticed(x)
    prior = values[:, 0]
    assert np.all((prior > 0) & (prior < 1))
    return prior, err


def resample_ratio(weight, delta, indices):
    w = weight.reshape(12, 4, 8).sum(-1)
    g = (weight * delta).reshape(12, 4, 8).sum(-1)
    panel = g.reshape(3, -1).sum(-1) / w.reshape(3, -1).sum(-1)
    draws = g[indices].sum((1, 2)) / w[indices].sum((1, 2))
    assert np.isfinite(draws).all()
    return {
        "mean": float(g.sum() / w.sum()),
        "panels": panel.tolist(),
        "bounds": np.quantile(draws, [0.025, 0.975]).tolist(),
    }, draws


def evaluate(prior, t, off, on, y):
    law = distribution()
    p = prior[:, None]
    odds = (p * law[:, 1]) / ((1 - p) * law[:, 0])
    weights = law.T[t.astype(int)]
    low = np.sum(weights * (odds < 0.25), axis=-1)
    high = np.sum(weights * (odds > 4), axis=-1)
    assert (low + high <= 1 + 1e-12).all()
    rng = np.random.default_rng(89701)
    indices = np.arange(12)[None, :, None], rng.integers(4, size=(50000, 12, 4))
    panels, curves = {}, {}
    wrong = np.where(t[:, None], off, on)
    correct = np.where(t[:, None], on, off)

    def loss(q):
        return ((q - y) ** 2)[:, 4:].mean(-1)

    for key, w, fixed, switch in (("return", low, off, t), ("withdraw", high, on, ~t)):
        gain = loss(fixed) - loss(correct)
        values, curves[key] = resample_ratio(w, gain, indices)
        a = values["mean"]
        c = float(np.average(loss(fixed) - loss(wrong), weights=w))
        zero = a / (a - c) if a != c else None
        panels[key] = {
            "expectedCount": float(w.sum()),
            "expectedRevisions": float(w[switch].sum()),
            "gain": values,
            "errorAtTie": zero if zero is not None and 0 <= zero <= 1 else None,
            "hardGain": {str(e): (1 - e) * a + e * c for e in (0.01, 0.05, 0.10)},
        }
    difference = curves["withdraw"] - curves["return"]
    interval = np.quantile(difference, [0.025, 0.975])
    gap = np.array(panels["withdraw"]["gain"]["panels"]) - np.array(
        panels["return"]["gain"]["panels"]
    )
    return {
        "groups": panels,
        "difference": {
            "panels": gap.tolist(),
            "mean": panels["withdraw"]["gain"]["mean"]
            - panels["return"]["gain"]["mean"],
            "bounds": interval.tolist(),
            "pass": bool(gap.min() > 0 and interval[0] > 0),
        },
    }


def report():
    x, t, y = restore.error.data()
    prior, err = original(x)
    _, off, on, _ = trial.choice.decode(x)
    return {
        "run": 897,
        "heldTargets": 3072,
        "newTargets": 0,
        "simulatedNotices": True,
        "historiesPerEnvironment": 8840,
        "maxStateError": err,
        **evaluate(
            prior, t.ravel(), off.reshape(384, 8), on.reshape(384, 8), y.reshape(384, 8)
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
