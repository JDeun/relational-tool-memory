"""R2581–2583. Test conditional contributions of a frozen internal relation read."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_residual as residual
import torch

stable = residual.stable
original = residual.original
train = original.train
fit = original.fit
joint = original.joint
gate = original.gate
score = original.score
prev = original.prev
MAIN = (
    "mlp6",
    "mlp64",
    "mixed",
    "permuted",
    "linearized",
    "relationOff",
    "unprojected",
    "direct",
    "original",
    "group",
    "trace_mlp",
    "full",
)


def fold(features, readout, coef):
    w = coef.reshape(-1, 14)
    assert w.shape == (5, 14) or w.shape == (4, 14)
    local = readout @ w[-4:]
    if len(w) == 5:
        local = local + w[0]
    return np.einsum("...ti,...i->...t", features, local)


def infer(features, values, coef, heads):
    x = residual.design(features, values["direct"])
    t = fold(features, values["direct"], coef)
    np.testing.assert_allclose(t, x @ coef, rtol=0, atol=1e-11)
    common = np.clip(1 + t, 0, 1)
    rates = {"direct": common}
    errors = {}
    for k in (*heads, "relationOff"):
        row = heads["internal" if k == "relationOff" else k]
        v = values["internal" if k == "unprojected" else k]
        dx = fold(features, values["direct"], row["folded"])
        dz = fold(features, v, row["theta"])
        a = np.clip(common + dx + dz, 0, 1)
        z = residual.interactions(features, v)
        max_diff = 0.0
        for h in range(0, len(features), 32):
            sl = slice(h, h + 32)
            expected = np.clip(
                common[sl] + (z[sl] - x[sl] @ row["projection"]) @ row["theta"], 0, 1
            )
            max_diff = max(max_diff, float(abs(expected - a[sl]).max()))
        assert max_diff < 1e-10
        errors[k] = max_diff
        if k == "direct":
            np.testing.assert_allclose(a, common, atol=1e-10, rtol=0)
        else:
            rates[k] = a
    return rates, errors


def forecasts(replay, ctx, stop, raw, weights, baseline, models, fitted):
    inputs = prev.inputs(replay, ctx, stop)
    pred, audit = prev.forecasts(inputs, ctx, {"trace_mlp": weights["trace_mlp"]})
    x, _, active, b, f = inputs
    idx = (*np.indices(stop.shape), stop)
    with np.load(train.data.PATH) as doc:
        src = doc["test_x"][idx]
    key = fit.groups(b, f, src[..., 1, 3].astype(int), stop, active, False)["disagree"]
    count, diff = score.trial.prefix.audit(key, ctx[1], ctx[2])
    assert count > 0 and diff == 0
    v = {k: np.tanh(raw[k][idx]) for k in (*residual.READ, "relationOff")}
    assert not v["relationOff"].any()
    features = prev.fit.features(x, f - b, True)
    q, errors = infer(features, v, *fitted)
    q["group"] = baseline[key]
    q["original"] = original.adjust(key, baseline, v["internal"], models["internal"])
    mass = (abs(f - b) > 1e-12) * train.W[None, :, None]
    audit["foldError"] = errors
    for k, u in q.items():
        a = np.where(active, u, 0.0)
        pred[k] = b + (f - b) * a
        np.testing.assert_array_equal(pred[k][~active], b[~active])
        n, err = score.trial.prefix.audit(np.stack([a, pred[k]], -1), ctx[1], ctx[2])
        assert n == count and err < 1e-10 and np.isfinite(pred[k]).all()
        audit[k] = {
            "prefixes": n,
            "error": err,
            "mean": float(np.average(a, weights=mass)),
            "ignored": float(np.average(a == 0, weights=mass)),
            "full": float(np.average(a == 1, weights=mass)),
            "up": float(np.average(a > q["direct"] + 1e-10, weights=mass)),
            "down": float(np.average(a < q["direct"] - 1e-10, weights=mass)),
        }
    assert set(pred) == {"none", "internal", *MAIN}
    return pred, audit


def report(replay, lock):
    raw, _, weights, _ = joint.verify(gate.cf.SOURCE)
    ref_path = train.PATH.with_name("rtm-autoresearch-2531-pooling.json")
    assert fit.centers.model.sha(ref_path) == stable.REFERENCE
    ref = json.loads(ref_path.read_text())
    ctx = joint.old.score.test.prepare(replay)
    baseline, models = original.material(stable.LOCK)
    fitted = residual.load(lock)
    early = ctx[4]["internal"]
    rows = {}
    samples = []
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = forecasts(
            replay, ctx, stop, raw, weights, baseline, models, fitted
        )
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k in ("none", "full", "trace_mlp", "group", "original"):
            np.testing.assert_allclose(
                brier[k],
                ref["profiles"][name]["brier"]["internal" if k == "original" else k],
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
        "run": 2583,
        "train": lock,
        "reference": stable.REFERENCE,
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
