"""R2529–2531. Compare pooled trust and individual RTM adjustments on development data."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_pooling as fit
import torch

gate = fit.gate
joint = gate.joint
score = gate.score
prev = gate.prev
train = fit.train
MAIN = (
    *fit.centers.READ[1:],
    "raw",
    "group",
    "relationOff",
    "individual",
    "trace_mlp",
    "full",
)


def material(lock):
    assert fit.centers.model.sha(fit.PATH) == lock
    doc = json.loads(fit.PATH.read_text())
    assert doc["input"] == train.old.SOURCE and doc["source"] == fit.study.prior.CENTER
    assert doc["trace"] == fit.centers.Z_HASH and doc["penalty"] > 0
    baseline = np.array(doc["stages"]["disagree"]["alpha"])
    assert (
        baseline.shape == (fit.LEAVES,) and 0 <= baseline.min() <= baseline.max() <= 1
    )
    assert set(doc["models"]) == {*fit.centers.READ, "raw"}
    for k, v in doc["models"].items():
        assert v["maxError"] < 1e-11
        for key in ("centers", "coef"):
            a = np.array(v[key])
            assert (
                a.shape == (fit.LEAVES, 16 if k == "raw" else 4)
                and np.isfinite(a).all()
            )
    return baseline, doc["models"]


def adjust(key, base, features, params):
    mu = np.asarray(params["centers"])[key]
    theta = np.asarray(params["coef"])[key]
    effect = np.einsum("...i,...i->...", features[..., None, :] - mu, theta)
    return np.clip(base[key] + effect, 0, 1)


def forecasts(replay, ctx, stop, raw, theta, weights, baseline, models):
    inputs = prev.inputs(replay, ctx, stop)
    pred, audit = prev.forecasts(inputs, ctx, {"trace_mlp": weights["trace_mlp"]})
    x, _, active, b, f = inputs
    idx = (*np.indices(stop.shape), stop)
    with np.load(train.data.PATH) as doc:
        src = doc["test_x"][idx]
    key = fit.groups(b, f, src[..., 1, 3].astype(int), stop, active, False)["disagree"]
    count, diff = score.trial.prefix.audit(key, ctx[1], ctx[2])
    assert count > 0 and diff == 0
    v = {k: np.tanh(raw[k][idx]) for k in fit.centers.READ}
    v["raw"] = src.reshape(*stop.shape, 16)
    v["relationOff"] = np.tanh(raw["relationOff"][idx])
    assert not v["relationOff"].any()
    q = {"group": baseline[key]}
    for k, z in v.items():
        p = models["internal" if k == "relationOff" else k]
        q[k] = adjust(key, baseline, z, p)
        g = np.arange(fit.LEAVES)
        np.testing.assert_array_equal(
            adjust(g[:, None], baseline, np.asarray(p["centers"]), p)[:, 0], baseline
        )
    features = prev.fit.features(x, f - b, True)
    q["individual"] = joint.predict(raw["internal"][idx], theta["internal"], features)
    mass = (abs(f - b) > 1e-12) * train.W[None, :, None]
    for k, u in q.items():
        a = np.where(active, u, 0.0)
        pred[k] = b + (f - b) * a
        np.testing.assert_array_equal(pred[k][~active], b[~active])
        n, err = score.trial.prefix.audit(np.stack([a, pred[k]], -1), ctx[1], ctx[2])
        assert n == count and err < 1e-10 and np.isfinite(pred[k]).all()
        audit[k] = {
            "prefixes": n,
            "error": err,
            "mean": float((a * mass).sum() / mass.sum()),
            "ignored": float(((a == 0) * mass).sum() / mass.sum()),
            "full": float(((a == 1) * mass).sum() / mass.sum()),
            "adjustment": float((abs(a - q["group"]) * mass).sum() / mass.sum()),
        }
    return pred, audit


def report(replay, lock):
    raw, theta, weights, _ = joint.verify(gate.cf.SOURCE)
    ref_path = train.PATH.with_name("rtm-autoresearch-2494-joint.json")
    assert fit.centers.model.sha(ref_path) == gate.cf.REF
    ref = json.loads(ref_path.read_text())
    ctx = joint.old.score.test.prepare(replay)
    baseline, models = material(lock)
    early = ctx[4]["internal"]
    rows = {}
    samples = []
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = forecasts(
            replay, ctx, stop, raw, theta, weights, baseline, models
        )
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k in ("none", "full", "trace_mlp", "individual"):
            np.testing.assert_allclose(
                brier[k],
                ref["profiles"][name]["brier"]["internal" if k == "individual" else k],
                rtol=0,
                atol=1e-13,
            )
        protected = {
            k: score.trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        group_return = score.trial.compare(
            risk["full"] - risk["group"], masks["returnedRule"], ctx[-1]
        )
        profiles[name] = {
            "groupOverFullReturn": group_return,
            "audit": audit,
            "protected": protected,
            "brier": brier,
        }
        for key in MAIN:
            for phase in score.TARGET:
                r, draw = gate.cf.study.contrast(
                    risk[key] - risk["internal"], masks[phase], ctx[-1]
                )
                rows[f"{name}/{key}/{phase}"] = r
                samples.append(draw)
    assert len(ctx[-1]) == 20000
    critical, lower = gate.cf.study.simultaneous(
        np.array([r["mean"] for r in rows.values()]), np.column_stack(samples)
    )
    for i, r in enumerate(rows.values()):
        r["lower"] = None if lower is None else float(lower[i])
    return {
        "run": 2531,
        "train": lock,
        "reference": gate.cf.REF,
        "profiles": profiles,
        "critical": critical,
        "rows": rows,
        "pass": joint.decide(rows, profiles),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
