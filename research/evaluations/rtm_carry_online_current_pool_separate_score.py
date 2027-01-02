"""R2605–2607. Compare separate and tied trust weights on the same delayed replies."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_separate_fit as fit
import rtm_carry_online_current_pool_uniform_score as earlier
import torch

REF = "f777050d3a62cb55028b5b3dd55cc6bc08d8f8e17b92d82292de5e70bab845b9"
direction = fit.reply.direction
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
    "previous",
    "expected",
    "innovation",
    "tied",
    "trace_mlp",
    "full",
)


def fold_parts(features, parts, theta):
    assert theta.shape == (56 * len(parts),)
    return sum(
        run.fold(features, v, w)
        for v, w in zip(parts, theta.reshape(-1, 56), strict=True)
    )


def forecasts(replay, ctx, stop, raw, weights, fitted, heads, table):
    inputs = run.prev.inputs(replay, ctx, stop)
    pred, audit = run.prev.forecasts(inputs, ctx, {"trace_mlp": weights["trace_mlp"]})
    x, _, active, b, f = inputs
    idx = (*np.indices(stop.shape), stop)
    features = run.prev.fit.features(x, f - b, True)
    actual = np.tanh(raw["internal"][idx])
    direct = np.tanh(raw["direct"][idx])
    coef, older = fitted
    a = np.clip(1 + run.fold(features, direct, coef), 0, 1)
    v = {k: tuple(t[idx] for t in parts) for k, parts in table.items()}
    for k in fit.base.READ:
        np.testing.assert_allclose(np.tanh(raw[k][idx]), sum(v[k]), atol=1e-8, rtol=0)
    assert not any(part.any() for part in v["relationOff"])
    v["previous"] = (actual,)
    q = {"common": a}
    full_x = fit.base.design(features, direct)
    errors = {}
    for k, z in v.items():
        row = (
            older["internal"]
            if k == "previous"
            else heads["internal" if k == "relationOff" else k]
        )
        q[k] = np.clip(
            a
            + run.fold(features, direct, row["folded"])
            + fold_parts(features, z, row["theta"]),
            0,
            1,
        )
        diff = 0.0
        for h in range(0, len(b), 32):
            s = slice(h, h + 32)
            u = (
                fit.design(features[s], tuple(t[s] for t in z))
                - full_x[s] @ row["projection"]
            )
            ref = np.clip(a[s] + u @ row["theta"], 0, 1)
            diff = max(diff, float(abs(q[k][s] - ref).max()))
        assert diff < 1e-10
        errors[k] = diff
    audit["foldError"] = errors
    mass = (abs(f - b) > 1e-12) * train.W[None, :, None]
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
    assert set(pred) == {"none", "internal", *MAIN}
    return pred, audit


def report(replay, lock):
    raw, _, weights, _ = joint.verify(gate.cf.SOURCE)
    ref_path = train.PATH.with_name("rtm-autoresearch-2600-replies.json")
    assert stable.model.sha(ref_path) == REF
    ref = json.loads(ref_path.read_text())
    ctx = joint.old.score.test.prepare(replay)
    fitted = fit.base.load(direction.LOCK)
    heads, source = fit.load(lock)
    table, errors = fit.pairs(source, True)
    early = ctx[4]["internal"]
    rows = {}
    samples = []
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = forecasts(replay, ctx, stop, raw, weights, fitted, heads, table)
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k in (
            "none",
            "full",
            "trace_mlp",
            "common",
            "previous",
            "expected",
            "innovation",
        ):
            np.testing.assert_allclose(
                brier[k],
                ref["profiles"][name]["brier"][{"innovation": "internal"}.get(k, k)],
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
        "run": 2607,
        "reads": source,
        "replyErrors": errors,
        "train": lock,
        "reference": REF,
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
