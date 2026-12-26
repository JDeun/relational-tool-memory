"""R2634–2635. Does learning how far to propagate a verified fact improve trust?"""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_propagate_fit as fit
import rtm_carry_online_current_pool_reply_score as prev
import torch

score = prev.score
train = fit.train
run = prev.run
REF = fit.data.hull.prev.REF
MAIN = (
    *fit.NAMES[1:],
    "relationOff",
    "local",
    "channel",
    "full",
    "fixed",
    "fixedDirect",
    "trace_mlp",
)


def material(replay, lock):
    raw, _, weights, _ = prev.joint.verify(prev.gate.cf.SOURCE)
    path = train.PATH.with_name("rtm-autoresearch-2600-replies.json")
    assert prev.stable.model.sha(path) == REF
    ref = json.loads(path.read_text())
    heads, source = fit.load(lock)
    q = fit.branches(source, True)
    ctx = prev.joint.old.score.test.prepare(replay)
    fixed, read = prev.fit.load(ref["train"])
    old, _ = prev.fit.vectors(read, True)
    coef, _ = fit.base.load(prev.direction.LOCK)
    return ctx, ref, (raw, weights, heads, q, fixed, old, coef)


def outside(b, f, q):
    return (q < np.minimum(b, f) - 1e-12) | (q > np.maximum(b, f) + 1e-12)


def forecasts(replay, ctx, stop, data):
    raw, weights, heads, branches, fixed, old, coef = data
    inputs = run.prev.inputs(replay, ctx, stop)
    pred, audit = run.prev.forecasts(inputs, ctx, {"trace_mlp": weights["trace_mlp"]})
    x, _, active, b, f = inputs
    idx = (*np.indices(stop.shape), stop)
    q = branches[idx].copy()
    np.testing.assert_allclose(q[..., 2], f, atol=1e-11, rtol=0)
    q[..., 2] = f
    np.testing.assert_array_equal(
        q[~active], np.broadcast_to(b[..., None], q.shape)[~active]
    )
    pred.update(local=q[..., 0], channel=q[..., 1])
    features = run.prev.fit.features(x, f - b, True)
    v = {k: np.tanh(val[idx]) for k, val in raw.items()}
    common = np.clip(1 + run.fold(features, v["direct"], coef), 0, 1)
    for k, name in (("internal", "fixed"), ("direct", "fixedDirect")):
        row = fixed[k]
        rate = np.clip(
            common
            + run.fold(features, v["direct"], row["folded"])
            + run.fold(features, old[k][idx], row["theta"]),
            0,
            1,
        )
        pred[name] = b + np.where(active, rate, 0) * (f - b)
    mass = (abs(f - b) > 1e-12) * train.W[None, :, None]
    audit["outside"] = float(
        np.average(outside(b, f, q[..., 0]) | outside(b, f, q[..., 1]), weights=mass)
    )
    assert not v["relationOff"].any() and not v["experienceOff"].any()
    for k in (*heads, "relationOff"):
        theta = heads["internal" if k == "relationOff" else k]
        design = fit.design(features, v, k)
        w = fit.simplex(design @ theta.T)
        w[~active] = [0.0, 0.0, 1.0]
        pred[k] = (w * q).sum(-1)
        np.testing.assert_allclose(
            pred[k],
            f + ((q[..., :2] - f[..., None]) * w[..., :2]).sum(-1),
            atol=1e-13,
            rtol=0,
        )
        n, err = score.trial.prefix.audit(w, ctx[1], ctx[2])
        assert n > 0 and err < 1e-10
        audit[k] = {
            "prefixes": n,
            "error": err,
            "weights": [
                float(np.average(r, weights=mass)) for r in np.moveaxis(w, -1, 0)
            ],
            "outside": float(np.average(outside(b, f, pred[k]), weights=mass)),
        }
    assert set(pred) == {"internal", "none", *MAIN} and len(MAIN) == 15
    for p in pred.values():
        np.testing.assert_array_equal(p[~active], b[~active])
    n, err = score.trial.prefix.audit(np.stack(list(pred.values()), -1), ctx[1], ctx[2])
    assert n > 0 and err < 1e-10
    audit["prefixes"] = n
    audit["error"] = err
    return pred, audit


def report(replay, lock):
    ctx, ref, data = material(replay, lock)
    early = ctx[4]["internal"]
    rows = {}
    samples = []
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = forecasts(replay, ctx, stop, data)
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k in ("none", "full", "trace_mlp", "fixed", "fixedDirect"):
            np.testing.assert_allclose(
                brier[k],
                ref["profiles"][name]["brier"][
                    {"fixed": "internal", "fixedDirect": "direct"}.get(k, k)
                ],
                atol=1e-13,
                rtol=0,
            )
        protected = {
            k: score.trial.compare(risk["none"] - risk["internal"], masks[k], ctx[-1])
            for k in score.PROTECT
        }
        profiles[name] = {"audit": audit, "protected": protected, "brier": brier}
        for key in MAIN:
            for phase in score.TARGET:
                r, draw = prev.gate.cf.study.contrast(
                    risk[key] - risk["internal"], masks[phase], ctx[-1]
                )
                rows[f"{name}/{key}/{phase}"] = r
                samples.append(draw)
    assert len(ctx[-1]) == 20000
    critical, lower = prev.gate.cf.study.simultaneous(
        np.array([r["mean"] for r in rows.values()]), np.column_stack(samples)
    )
    for i, r in enumerate(rows.values()):
        r["lower"] = None if lower is None else float(lower[i])
    return {
        "run": 2635,
        "train": lock,
        "reference": REF,
        "profiles": profiles,
        "critical": critical,
        "rows": rows,
        "pass": prev.earlier.qualified(rows, profiles),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
