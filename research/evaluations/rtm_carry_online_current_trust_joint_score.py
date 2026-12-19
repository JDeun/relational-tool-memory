"""R2492–2494. Compare frozen four-output RTM scores on the development histories."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_joint as fit
import rtm_carry_online_current_trust_traces_score as prev
import torch

score = prev.score
study = prev.study
train = prev.train
old = prev.old
REF = "c5507aaa4205c697c98a85ce907d6a8405f5d64448bfa1d9d89983e743a038fb"
MAIN = (*fit.READ[1:], "trace_internal", "trace_mlp", "full")


def verify(lock):
    model = fit.model
    assert model.sha(fit.PATH) == lock
    ref_path = train.PATH.with_name("rtm-autoresearch-2486-traces.json")
    assert model.sha(ref_path) == REF
    weights, _ = prev.material()
    weights = {k: weights[k] for k in ("trace_internal", "trace_mlp")}
    with np.load(fit.PATH) as f, np.load(train.data.PATH) as d:
        assert str(f["input"]) == old.SOURCE and tuple(f["names"]) == fit.READ
        np.testing.assert_array_equal(f["order"], model.order().numpy())
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        np.testing.assert_array_equal(f["ids"], model.net.base.IDS)
        assert (
            f["checks"].shape == (6,)
            and abs(f["checks"]).max() < 1e-8
            and (f["scales"] > 0).all()
        )
        data = f["scores"]
        assert data.shape == (10, 384, 9, 4, 4) and np.isfinite(data).all()
        raw = dict(zip(fit.READ, data, strict=True))
        assert not any(
            raw[k].any() for k in ("constant", "relationOff", "experienceOff")
        )
        x = d["test_x"]
        with np.load(old.prior.memory.PATH) as m:
            train.data.rank.audit(
                np.moveaxis(data, 0, -1)[:, :, train.data.rank.T], m["flips"]
            )
        theta = {}
        for k in fit.FIT:
            initial, start = fit.initialize(k)
            t = f[k + "_theta"]
            loss = f[k + "_loss"]
            assert loss.shape == (256,) and np.isfinite(loss).all()
            assert t.shape == start.shape and np.isfinite(t).all()
            assert f[k].shape == initial.shape and np.isfinite(f[k]).all()
            theta[k] = t
        for k in fit.WIDTH:
            a, b, c, e = np.split(f[k], np.array([16, 17, 21]) * fit.WIDTH[k])
            hidden = np.tanh(x.reshape(-1, 16) @ a.reshape(16, -1) + b)
            s = hidden @ c.reshape(-1, 4) + e
            np.testing.assert_allclose(
                raw[k].reshape(-1, 4), s - s.mean(-1, keepdims=True), rtol=0, atol=1e-10
            )
        ref = old.score.test
        assert model.sha(ref.PATHS["0.8B"]) == ref.LOCKS[0]
        with np.load(ref.PATHS["0.8B"]) as r:
            assert float(r["scale"]) == f["scales"][0]
            for k in ("direct", "mixed", "linearized"):
                a, b = f["internal" if k == "linearized" else k]
                u, v = x[..., 0, :] @ a, x[..., 1, :] @ b
                if k == "direct":
                    h = u * v
                    z = h[..., ::2] - h[..., 1::2]
                    z = z - z.mean(-1, keepdims=True)
                else:
                    z = np.einsum("...i,kij,...j->...k", u, r["mixed"], v) / r["scale"]
                np.testing.assert_allclose(raw[k], z, rtol=0, atol=1e-10)
    return raw, theta, weights, json.loads(ref_path.read_text())["profiles"]


def predict(raw, theta, x):
    v = np.tanh(raw)
    c = theta[0] if len(theta) == 1 else theta[0] + v @ theta[1:]
    if len(theta) > 1:
        c = c[..., None, :]
    return 1 / (1 + np.exp(-(x * c).sum(-1)))


def outputs(replay, ctx, stop, raw, theta, weights):
    inputs = prev.inputs(replay, ctx, stop)
    result, audit = prev.forecasts(inputs, ctx, weights)
    x, _, active, b, f = inputs
    design = prev.fit.features(x, f - b, True)
    idx = (*np.indices(stop.shape), stop)
    matter = abs(f - b) > 1e-12
    mass = np.einsum("hpt,p->", matter, train.W)
    alpha = {}
    for key, s in raw.items():
        t = theta.get(key, theta["internal"])
        a = predict(s[idx], t, design)
        check = fit.alpha(
            torch.from_numpy(s[idx]), torch.from_numpy(t), torch.from_numpy(design)
        )
        np.testing.assert_allclose(a, check.numpy(), rtol=0, atol=1e-12)
        a = np.where(active, a, 0.0)
        alpha[key] = a
        pred = b + (f - b) * a
        assert np.isfinite(pred).all() and 0 <= a.min() <= a.max() <= 1
        np.testing.assert_array_equal(pred[~active], b[~active])
        count, err = score.trial.prefix.audit(np.stack([a, pred], -1), ctx[1], ctx[2])
        assert count > 0 and err < 1e-10
        audit[key] = {
            "prefixes": count,
            "error": err,
            "mean": float(np.einsum("hpt,p->", matter * a, train.W) / mass),
        }
        result[key] = pred
    np.testing.assert_array_equal(result["experienceOff"], result["relationOff"])
    change = matter & (abs(alpha["internal"] - alpha["relationOff"]) >= 0.01)
    return result, audit, float(np.einsum("hpt,p->", change, train.W) / mass)


def decide(rows, profiles):
    assert len(rows) == 48 and len(profiles) == 2
    return all(
        r["lower"] is not None and r["lower"] > 0 for r in rows.values()
    ) and all(
        p["protected"][k]["mean"] >= 0 for p in profiles.values() for k in score.PROTECT
    )


def report(replay, lock):
    raw, theta, weights, ref = verify(lock)
    ctx = old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    rows = {}
    samples = []
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit, changed = outputs(replay, ctx, stop, raw, theta, weights)
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k in ("none", "full", *weights):
            np.testing.assert_allclose(
                brier[k], ref[name]["brier"][k], rtol=0, atol=1e-13
            )
        protected = {
            k: score.trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        profiles[name] = {
            "audit": audit,
            "changed": changed,
            "protected": protected,
            "brier": brier,
        }
        for key in MAIN:
            for phase in score.TARGET:
                r, draw = study.contrast(
                    risk[key] - risk["internal"], masks[phase], ctx[-1]
                )
                rows[f"{name}/{key}/{phase}"] = r
                samples.append(draw)
    assert len(ctx[-1]) == 20000
    critical, lower = study.simultaneous(
        np.array([r["mean"] for r in rows.values()]), np.column_stack(samples)
    )
    for i, r in enumerate(rows.values()):
        r["lower"] = None if lower is None else float(lower[i])
    return {
        "run": 2494,
        "train": lock,
        "reference": REF,
        "profiles": profiles,
        "critical": critical,
        "rows": rows,
        "pass": decide(rows, profiles),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
