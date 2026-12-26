"""R2831–2834. Evaluate a learned paired response write against static memory."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_response_write_fit as fit
import torch

prior = fit.prior
study = prior.study
score = prior.score
SOURCE = "a19ee1aa62ddbafac3fa4acf02d207ba8b663332674b14e2fbdb3de1738c5c06"
MAIN = (*fit.READ[1:], "scalar", "full", "none", "former", "release", "formerDirect")


def verify(lock):
    assert fit.model.sha(fit.PATH) == lock
    pairs, live = fit.inputs(False)
    common = fit.fixed().numpy()
    signals = {}
    with np.load(study.policy.old.score.test.PATHS["0.8B"]) as src:
        kernel, scale = src["mixed"], float(src["scale"])
    with np.load(fit.PATH) as f:
        assert tuple(f["names"]) == fit.READ and tuple(f["sources"]) == (
            fit.TRAIN,
            fit.DEV,
            fit.COMMON,
        )
        np.testing.assert_array_equal(f["order"], fit.model.order().numpy())
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        np.testing.assert_array_equal(f["common"], common)
        assert f["checks"].shape == (6,) and abs(f["checks"]).max() < 1e-8
        raw = f["scores"]
        assert raw.shape == (len(fit.READ), 384, 9, 4, 2, 4) and np.isfinite(raw).all()
        np.testing.assert_allclose(
            raw[0, ..., 1, :], raw[-1, ..., 1, :], atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(raw[-2], 0.0)
        for k in (*fit.FIT, "scalar"):
            l, t = f[k + "_loss"], f[k + "_theta"]
            assert l.shape == (256,) and t.shape == (1 if k == "scalar" else 4, 20)
            assert np.isfinite(l).all() and np.isfinite(t).all()
        for k, v in zip(fit.READ, raw, strict=True):
            if k in fit.FIT and k != "internal":
                np.testing.assert_allclose(
                    study.prev.reconstruct(pairs, k, f[k], kernel, scale),
                    v,
                    atol=1e-10,
                    rtol=0,
                )
            tag = k if k in fit.FIT else "internal"
            s = np.tanh(v[..., 0, :]) - np.tanh(v[..., 1, :])
            assert np.max(abs(s[pairs[..., 0, 1, 4] == 0]), initial=0.0) < 1e-10
            signals[k] = (s, f[tag + "_theta"])
        signals["scalar"] = (pairs[..., 0, 1, 4:5], f["scalar_theta"])
    return common, signals, live


def predictions(replay, ctx, stop, common, weights):
    fixed, signals, live = weights
    idx = (*np.indices(stop.shape), stop)
    b, f, valid, active, plus, _, _, actions = prior.material(
        replay, ctx, stop, *common
    )
    mask = live[idx]
    stats, pooled = common[1:3]
    columns = study.policy.baseline.prev.inputs(replay, ctx, stop)[0]
    _, x, _ = fit.base.prior.features(columns, b, f, stats[idx], pooled[idx])
    assert (mask <= active).all()
    frozen = study.choice(x[..., 15], x @ fixed)
    pred = {
        "full": f,
        "none": b,
        "former": prior.prediction(actions["internal"], b, f),
        "formerDirect": prior.prediction(actions["direct"], b, f),
        "release": prior.prediction(
            prior.release(actions["internal"], valid, plus), b, f
        ),
    }
    histories = []
    for k, (s, t) in signals.items():
        z = s[idx]
        a = fit.gate(*(torch.from_numpy(u) for u in (x, fixed, z, t, mask))).numpy()
        offset = np.einsum("...i,ij,...tj->...t", z, t, x) * mask
        np.testing.assert_allclose(
            a, study.choice(x[..., 15], x @ fixed + offset), atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(a[~mask], frozen[~mask], atol=1e-12, rtol=0)
        if k == "relationOff":
            np.testing.assert_allclose(a, frozen, atol=1e-12, rtol=0)
        pred[k] = prior.prediction(a, b, f)
        histories.append(a)
    assert set(pred) == {"internal", *MAIN}
    for p in pred.values():
        assert np.isfinite(p).all() and p.min() >= -1e-11 and p.max() <= 1 + 1e-11
        np.testing.assert_array_equal(p[~active], b[~active])
    np.testing.assert_array_equal(pred["internal"][~mask], pred["relationOff"][~mask])
    count, err = score.trial.prefix.audit(
        np.stack([*pred.values(), *histories, mask], -1), ctx[1], ctx[2]
    )
    assert count > 0 and err < 1e-10
    w = valid * prior.W
    diagnostics = {}
    for k in ("relationOff", "direct", "reversed", "scalar"):
        delta = abs(pred["internal"] - pred[k])
        diagnostics[k] = {
            "mean": float(np.average(delta, weights=w)),
            "changed": float(np.average(delta > 1e-12, weights=w)),
        }
    return pred, {
        "prefixes": count,
        "error": err,
        "available": float(np.average(mask, weights=w)),
        "movement": diagnostics,
    }


def report(replay, lock):
    last = study.policy.reference("2824-evidence", SOURCE)
    _, ref, ctx, common = prior.inputs(replay, last["evidence"])
    weights = verify(lock)
    early = ctx[4]["internal"]
    rows, samples, profiles = {}, {}, {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = predictions(replay, ctx, stop, common, weights)
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k, key in (
            ("former", "internal"),
            ("formerDirect", "direct"),
            ("full", "full"),
            ("none", "none"),
            ("relationOff", "relationOff"),
        ):
            assert abs(brier[k] - ref["profiles"][name]["brier"][key]) < 1e-13
        for phase in score.TARGET:
            assert (
                abs(
                    (risk["full"] - risk["release"])[masks[phase]].mean()
                    - last["rows"][f"{name}/vs_full/{phase}"]["mean"]
                )
                < 1e-13
            )
        protected = {
            k: score.trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        profiles[name] = {"brier": brier, "protected": protected, "audit": audit}
        for k in MAIN:
            same = np.array_equal(pred["internal"], pred[k])
            for phase in score.TARGET:
                r, draw = study.policy.gate.cal.study.contrast(
                    risk[k] - risk["internal"], masks[phase], ctx[-1]
                )
                tag = f"{name}/{k}/{phase}"
                rows[tag] = {**r, "identical": same}
                samples[tag] = draw
    return {
        "run": 2834,
        "source": SOURCE,
        "train": lock,
        **study.policy.gate.finish(rows, samples, profiles, 48),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
