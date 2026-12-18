"""R2762–2764. Score reference-subtracted trust and compare fixed-baseline controls."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_reference_fit as fit
import rtm_carry_online_current_pool_training_reads as prior
import torch

policy = prior.policy
score = policy.score
MAIN = (*fit.READ[1:], "aligned", "neutral", "full", "none", "sameOnly")
PREVIOUS = "143778368fda4022e4453ac2770516778c09a445bf4a561449c0e2e5c7b399ae"


def reconstruct(x, kind, w, kernel, scale):
    if kind in fit.joint.WIDTH:
        a, b, c, e = np.split(w, np.array([16, 17, 21]) * fit.joint.WIDTH[kind])
        h = np.tanh(x.reshape(*x.shape[:-2], 16) @ a.reshape(16, -1) + b)
        y = h @ c.reshape(-1, 4) + e
    else:
        u = x[..., 0, :] @ w[0]
        v = x[..., 1, :] @ w[1]
        if kind == "mixed":
            return np.einsum("...i,kij,...j->...k", u, kernel, v) / scale
        assert kind == "direct"
        h = u * v
        y = h[..., ::2] - h[..., 1::2]
    return y - y.mean(-1, keepdims=True)


def verify(lock):
    assert fit.model.sha(fit.PATH) == lock
    previous = prior.prev.verify(prior.NEUTRAL)
    aligned = previous["aligned"]["internal"]
    neutral = previous["neutral"]["internal"]
    fixed = fit.common().numpy()
    train = prior.inputs()
    ref = policy.old.score.test
    assert fit.model.sha(ref.PATHS["0.8B"]) == ref.LOCKS[0]
    with np.load(ref.PATHS["0.8B"]) as f:
        kernel, scale = f["mixed"], float(f["scale"])
    with np.load(policy.train.data.PATH) as d:
        x = d["test_x"]
    with np.load(fit.PATH) as f:
        assert str(f["control"]) == fit.LOCK and tuple(f["names"]) == fit.READ
        assert (
            str(f["input"]) == policy.train.old.SOURCE
            and str(f["regimes"]) == fit.base.SOURCE
        )
        np.testing.assert_array_equal(f["order"], fit.model.order().numpy())
        np.testing.assert_array_equal(f["common"], fixed)
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert f["checks"].shape == (2, 6) and abs(f["checks"]).max() < 1e-8
        refs = f["refs"]
        for bit, step in np.ndindex((2, 4)):
            mask = train[:, :, step, 1, 3] == bit
            z = np.average(
                train[:, :, step][mask],
                axis=0,
                weights=np.broadcast_to(policy.train.W, mask.shape)[mask],
            )
            np.testing.assert_allclose(refs[bit, step], z, atol=1e-12, rtol=0)
        values = f["scores"]
        targets = f["ref_scores"]
        assert values.shape == (8, 384, 9, 4, 4) and targets.shape == (8, 2, 4, 4)
        assert np.isfinite(values).all() and np.isfinite(targets).all()
        assert not values[-1].any() and not targets[-1].any()
        result = {}
        for k, v, r in zip(fit.READ, values, targets, strict=True):
            key = "internal" if k == "relationOff" else k
            kind = fit.PLAIN.get(key, key)
            w, t = f[key], f[key + "_theta"]
            initial, coeff = fit.base.initialize(kind)
            assert w.shape == initial.shape and t.shape == coeff.shape
            losses = f[key + "_loss"]
            assert losses.shape == (256,) and all(
                np.isfinite(a).all() for a in (w, t, losses)
            )
            np.testing.assert_array_equal(t[:, :1], fixed)
            if k in fit.PLAIN:
                assert not r.any()
            if kind != "internal":
                np.testing.assert_allclose(
                    v, reconstruct(x, kind, w, kernel, scale), atol=1e-10, rtol=0
                )
                if k not in fit.PLAIN:
                    np.testing.assert_allclose(
                        r, reconstruct(refs, kind, w, kernel, scale), atol=1e-10, rtol=0
                    )
            z = np.tanh(v) - np.tanh(r)[x[..., 1, 3].astype(int), np.arange(4)]
            result[k] = (z, t)
        for k, (v, t) in (("aligned", aligned), ("neutral", neutral)):
            result[k] = (np.tanh(v), t)
    with np.load(policy.old.prior.memory.PATH) as m:
        rank = policy.train.data.rank
        rank.audit(
            np.stack([v[0] for v in result.values()], -1)[:, :, rank.T], m["flips"]
        )
    return result


def estimate(z, t, design, pair):
    rows = []
    for th in t:
        coef = th[0] + z @ th[1:]
        logit = (design * coef[..., None, :]).sum(-1)
        rows.append(1 / (1 + np.exp(-logit)))
    alpha = np.stack(rows, -1)
    mass, diff, same = np.moveaxis(
        pair[..., 0, :] + alpha * (pair[..., 1, :] - pair[..., 0, :]), -1, 0
    )
    pred = mass * diff + (1 - mass) * same
    actual = fit.gates(*(torch.from_numpy(v) for v in (z, t, design)))
    np.testing.assert_allclose(alpha, actual.numpy(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        pred, fit.base.blend(torch.from_numpy(pair), actual).numpy(), atol=1e-12, rtol=0
    )
    return pred, alpha


def forecasts(replay, ctx, stop, regimes, methods):
    x, _, active, b, f = policy.baseline.prev.inputs(replay, ctx, stop)
    design = fit.joint.traces.features(x, f - b, True)
    idx = (*np.indices(stop.shape), stop)
    stats = regimes[idx]
    assert not stats[~active].any()
    pair = fit.base.inputs(b, f, stats)
    base = fit.base.reg.split(b, f, stats)
    pred = {k: base[k] for k in ("none", "full", "sameOnly")}
    errors = {}
    for k, (z, t) in methods.items():
        y, a = estimate(z[idx], t, design, pair)
        pred[k] = np.where(active, y, b)
        if k == "relationOff":
            expected = fit.base.strength(
                torch.from_numpy(z[idx]), fit.common(), torch.from_numpy(design)
            )
            np.testing.assert_allclose(a, expected.numpy(), atol=1e-12, rtol=0)
        n, err = score.trial.prefix.audit(
            np.where(active[..., None], a, 0), ctx[1], ctx[2]
        )
        assert n > 0 and err < 1e-10
        errors[k] = err
    assert set(pred) == {"internal", *MAIN}
    for v in pred.values():
        np.testing.assert_array_equal(v[~active], b[~active])
        assert v.min() >= -1e-12 and v.max() <= 1 + 1e-12
    n, err = score.trial.prefix.audit(np.stack(list(pred.values()), -1), ctx[1], ctx[2])
    assert n > 0 and err < 1e-10
    return pred, {"prefixes": n, "error": err, "gateErrors": errors}


def report(replay, lock):
    methods = verify(lock)
    ref = policy.reference("2720-intercepts", PREVIOUS)
    earlier = policy.reference("2712-conditional", prior.prev.REF)
    regimes = fit.base.reg.load(fit.base.SOURCE, True)
    ctx = policy.old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    rows, samples, profiles = {}, {}, {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = forecasts(replay, ctx, stop, regimes, methods)
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k in ("none", "full", "sameOnly", "aligned", "neutral"):
            other = "neutral/internal" if k == "neutral" else k
            assert abs(brier[k] - ref["profiles"][name]["brier"][other]) < 1e-13
        assert (
            abs(brier["relationOff"] - earlier["profiles"][name]["brier"]["constant"])
            < 1e-13
        )
        protected = {
            k: score.trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        profiles[name] = {"audit": audit, "protected": protected, "brier": brier}
        for k in MAIN:
            same = np.array_equal(pred["internal"], pred[k])
            for phase in score.TARGET:
                r, draw = policy.gate.cal.study.contrast(
                    risk[k] - risk["internal"], masks[phase], ctx[-1]
                )
                tag = f"{name}/{k}/{phase}"
                rows[tag] = {**r, "identical": same}
                samples[tag] = draw
    return {
        "run": 2764,
        "train": lock,
        "previous": PREVIOUS,
        **policy.gate.finish(rows, samples, profiles, 48),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        output = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
