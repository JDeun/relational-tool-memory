"""R2622–2623. Test updates to the unexpected part of a verified reply."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_posterior_fit as fit
import rtm_carry_online_current_pool_uniform_score as earlier
import torch

hull = fit.post.hull
direction = fit.direction
run = direction.run
stable = run.stable
train = run.train
joint = run.joint
gate = run.gate
score = run.score
MAIN = (
    "direct",
    "mlp6",
    "mlp64",
    "mixed",
    "permuted",
    "linearized",
    "relationOff",
    "unprojected",
    "common",
    "fixed",
    "expected",
    "surprise",
    "separate",
    "trace_mlp",
    "full",
)


def fold(features, v, theta):
    coef = v @ theta.reshape(4, 14)
    return (features * coef).sum(-1)


def forecasts(replay, ctx, stop, raw, weights, fitted, heads, table):
    inputs = run.prev.inputs(replay, ctx, stop)
    pred, audit = run.prev.forecasts(inputs, ctx, {"trace_mlp": weights["trace_mlp"]})
    x, _, active, b, f = inputs
    idx = (*np.indices(stop.shape), stop)
    with np.load(fit.post.PATH) as p, np.load(train.data.PATH) as d:
        change = abs(p["dev"][idx] - d["test_x"][idx][..., 1, 2, None])
    features = run.prev.fit.features(x, f - b, True)
    actual = np.tanh(raw["internal"][idx])
    direct = np.tanh(raw["direct"][idx])
    coef, _ = fitted
    a = np.clip(1 + run.fold(features, direct, coef), 0, 1)
    v = {k: t[idx] for k, t in table.items()}
    np.testing.assert_allclose(
        np.broadcast_to(actual[..., None, :], v["internal"].shape),
        v["expected"] + v["internal"],
        atol=1e-8,
        rtol=0,
    )
    assert not v["relationOff"].any()
    q = {"common": a}
    full_x = fit.base.design(features, direct)
    errors = {}
    for k, z in v.items():
        row = heads["internal" if k == "relationOff" else k]
        q[k] = np.clip(
            a
            + run.fold(features, direct, row["folded"])
            + fold(features, z, row["theta"]),
            0,
            1,
        )
        diff = 0.0
        for h in range(0, len(b), 32):
            s = slice(h, h + 32)
            u = fit.interactions(features[s], z[s]) - full_x[s] @ row["projection"]
            ref = np.clip(a[s] + u @ row["theta"], 0, 1)
            diff = max(diff, float(abs(q[k][s] - ref).max()))
        assert diff < 1e-10
        errors[k] = diff
    audit["foldError"] = errors
    mass = (abs(f - b) > 1e-12) * train.W[None, :, None]
    audit["changed"] = float(np.average(change > 0.01, weights=mass))
    audit["meanChange"] = float(np.average(change, weights=mass))
    audit["maxChange"] = float(change[mass > 0].max())
    for k, alpha in q.items():
        rate = np.where(active, alpha, 0.0)
        pred[k] = b + (f - b) * rate
        np.testing.assert_array_equal(pred[k][~active], b[~active])
        n, err = score.trial.prefix.audit(np.stack([rate, pred[k]], -1), ctx[1], ctx[2])
        assert n > 0 and err < 1e-10
        audit[k] = {
            "prefixes": n,
            "error": err,
            "mean": float(np.average(rate, weights=mass)),
            "up": float(np.average(rate > a + 1e-10, weights=mass)),
            "down": float(np.average(rate < a - 1e-10, weights=mass)),
            "ignored": float(np.average(rate == 0, weights=mass)),
        }
    assert set(pred) == {"none", "internal", *MAIN} - {"fixed", "separate"}
    return pred, audit


def report(replay, lock):
    raw, _, weights, _ = joint.verify(gate.cf.SOURCE)
    ref_path = train.PATH.with_name("rtm-autoresearch-2607-separate.json")
    assert stable.model.sha(ref_path) == hull.REF
    ref = json.loads(ref_path.read_text())
    ctx = joint.old.score.test.prepare(replay)
    old, reads = hull.prev.fit.load(hull.LOCK)
    pair, _ = hull.prev.fit.pairs(reads, True)
    fitted = fit.base.load(direction.LOCK)
    heads, source = fit.load(lock)
    table, errors = fit.vectors(source, True)
    early = ctx[4]["internal"]
    rows = {}
    samples = []
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = forecasts(replay, ctx, stop, raw, weights, fitted, heads, table)
        prior, _ = hull.prev.forecasts(
            replay, ctx, stop, raw, weights, fitted, old, pair
        )
        pred.update(fixed=prior["innovation"], separate=prior["internal"])
        assert set(pred) == {"none", "internal", *MAIN}
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k in ("none", "full", "trace_mlp", "common", "fixed", "separate"):
            np.testing.assert_allclose(
                brier[k],
                ref["profiles"][name]["brier"][
                    {"fixed": "innovation", "separate": "internal"}.get(k, k)
                ],
                rtol=0,
                atol=1e-13,
            )
        protected = {
            k: score.trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        profiles[name] = {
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
        "run": 2623,
        "posterior": source,
        "replyErrors": errors,
        "train": lock,
        "reference": hull.REF,
        "profiles": profiles,
        "critical": critical,
        "rows": rows,
        "pass": earlier.qualified(rows, profiles),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
