"""R2591–2592. Test internal trust increases against uniform increments."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_uniform as uniform
import torch

direction = uniform.direction
run = uniform.run
stable = run.stable
residual = uniform.fit
original = run.original
fit = run.fit
score = run.score
train = run.train
joint = run.joint
gate = run.gate
MAIN = (*run.MAIN, "match", "best", "both")
DIRECTION = "439e2258d7590e42988fd45673843e0dddca97587c1c8da9ab0cd38dab97ada7"


def increase(rates, constants):
    a = rates["direct"]
    out = {k: np.maximum(a, v) for k, v in rates.items()}
    out["both"] = rates["internal"]
    for k in ("match", "best"):
        out[k] = a + constants[k] * (1 - a)
    return out


def forecasts(replay, ctx, stop, raw, weights, baseline, models, fitted, constants):
    inputs = run.prev.inputs(replay, ctx, stop)
    pred, audit = run.prev.forecasts(inputs, ctx, {"trace_mlp": weights["trace_mlp"]})
    x, _, active, b, f = inputs
    idx = (*np.indices(stop.shape), stop)
    with np.load(train.data.PATH) as doc:
        src = doc["test_x"][idx]
    key = fit.groups(b, f, src[..., 1, 3].astype(int), stop, active, False)["disagree"]
    v = {k: np.tanh(raw[k][idx]) for k in (*residual.READ, "relationOff")}
    assert not v["relationOff"].any()
    features = run.prev.fit.features(x, f - b, True)
    rates, _ = run.infer(features, v, *fitted)
    q = increase(rates, constants)
    q["group"] = baseline[key]
    q["original"] = original.adjust(key, baseline, v["internal"], models["internal"])
    mass = train.W[None, :, None] * (f - b) ** 2
    for k, r in q.items():
        a = np.where(active, r, 0.0)
        pred[k] = b + (f - b) * a
        np.testing.assert_array_equal(pred[k][~active], b[~active])
        n, err = score.trial.prefix.audit(np.stack([a, pred[k]], -1), ctx[1], ctx[2])
        assert n > 0 and err < 1e-10 and a.min() >= 0 and a.max() <= 1
        if k not in ("both", "group", "original"):
            assert (r >= q["direct"]).all()
        audit[k] = {
            "prefixes": n,
            "error": err,
            "lift": float(np.average(a - q["direct"], weights=mass)),
            "rate": float(np.average(a, weights=mass)),
            "above": float(np.average(a > q["direct"] + 1e-10, weights=mass)),
        }
    assert set(pred) == {"none", "internal", *MAIN}
    return pred, audit


def qualified(rows, profiles):
    assert len(rows) == 60 and len(profiles) == 2
    return all(
        r["lower"] is not None and r["lower"] > 0 for r in rows.values()
    ) and all(
        p["protected"][k]["mean"] >= 0 for p in profiles.values() for k in score.PROTECT
    )


def report(replay, lock):
    raw, _, weights, _ = joint.verify(gate.cf.SOURCE)
    ref_path = train.PATH.with_name("rtm-autoresearch-2583-residual.json")
    assert fit.centers.model.sha(ref_path) == direction.REF
    ref = json.loads(ref_path.read_text())
    ctx = joint.old.score.test.prepare(replay)
    baseline, models = original.material(stable.LOCK)
    fitted = residual.load(direction.LOCK)
    constants = uniform.load(lock)
    target = train.PATH.with_name("rtm-autoresearch-2587-direction.json")
    assert stable.model.sha(target) == DIRECTION
    check = json.loads(target.read_text())["rows"]
    early = ctx[4]["internal"]
    rows = {}
    samples = []
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = forecasts(
            replay, ctx, stop, raw, weights, baseline, models, fitted, constants
        )
        loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
        risk = dict(zip(pred, loss, strict=True))
        brier = {k: float(v.mean()) for k, v in risk.items()}
        for k in ("none", "full", "trace_mlp", "group", "direct", "both"):
            np.testing.assert_allclose(
                brier[k],
                ref["profiles"][name]["brier"]["internal" if k == "both" else k],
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
        for t in score.TARGET:
            assert (
                abs(
                    rows[f"{name}/direct/{t}"]["mean"] - check[f"{name}/{t}"]["gain"][0]
                )
                < 1e-12
            )
    assert len(ctx[-1]) == 20000
    critical, lower = gate.cf.study.simultaneous(
        np.array([r["mean"] for r in rows.values()]), np.column_stack(samples)
    )
    for i, r in enumerate(rows.values()):
        r["lower"] = None if lower is None else float(lower[i])
    return {
        "run": 2592,
        "train": lock,
        "reference": direction.REF,
        "profiles": profiles,
        "critical": critical,
        "rows": rows,
        "pass": qualified(rows, profiles),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
