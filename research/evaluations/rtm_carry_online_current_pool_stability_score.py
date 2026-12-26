"""R2558–2560. Use only adjustments stable under all eight omissions."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_stability as stable
import torch

original = stable.original
fit = stable.fit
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
    "original",
    "trace_mlp",
    "full",
)


def combine(base, adjustments):
    assert adjustments.shape == (8, *base.shape) and np.isfinite(adjustments).all()
    assert adjustments.min() >= 0 and adjustments.max() <= 1
    lo, hi = adjustments.min(0), adjustments.max(0)
    # Project the group rate onto the interval of eight clipped rates.
    # Inside the interval at least one fit vetoes any strict change.
    choice = np.clip(base, lo, hi)
    mixed = (lo < base) & (hi > base)
    tie = (lo == base) | (hi == base)
    np.testing.assert_array_equal(choice == base, mixed | tie)
    return choice, mixed, tie


def visible_rates(active, base, values):
    assert active.shape == base.shape and values.shape == (8, *base.shape)
    return np.where(active, values, base)


def rates(key, baseline, z, models):
    return np.stack([original.adjust(key, baseline, z, row) for row in models])


def forecasts(replay, ctx, stop, raw, weights, baseline, full_fit, models):
    inputs = prev.inputs(replay, ctx, stop)
    pred, audit = prev.forecasts(inputs, ctx, {"trace_mlp": weights["trace_mlp"]})
    _, _, active, b, f = inputs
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
    q["original"] = original.adjust(key, baseline, v["internal"], full_fit["internal"])
    mass = (abs(f - b) > 1e-12) * train.W[None, :, None]
    assert mass.sum() > 0
    fallbacks = {}
    for k, z in v.items():
        m = models["internal" if k == "relationOff" else k]
        # Before the reply, no vote or disagreement is observable.
        rates8 = visible_rates(active, q["group"], rates(key, baseline, z, m))
        q[k], mixed, tie = combine(q["group"], rates8)
        lo, hi = (rates8 - q["group"]).min(0), (rates8 - q["group"]).max(0)
        direct = np.where(lo > 0, lo, np.where(hi < 0, hi, 0.0))
        np.testing.assert_allclose(q[k] - q["group"], direct, atol=1e-15, rtol=0)
        count_veto, err = score.trial.prefix.audit(
            np.stack([mixed, tie], -1).astype(int), ctx[1], ctx[2]
        )
        assert count_veto == count and err == 0
        fallbacks[k] = {
            label: float((flag * mass).sum() / mass.sum())
            for label, flag in [
                ("mixed", mixed),
                ("tie", tie),
                ("unchanged", mixed | tie),
                ("up", lo > 0),
                ("down", hi < 0),
                ("ignoredAndUnchanged", (q[k] == 0) & (mixed | tie)),
            ]
        }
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
    for name, flags in fallbacks.items():
        audit[name].update(flags)
    return pred, audit


def report(replay, lock):
    raw, _, weights, _ = joint.verify(gate.cf.SOURCE)
    ref_path = train.PATH.with_name("rtm-autoresearch-2531-pooling.json")
    assert fit.centers.model.sha(ref_path) == stable.REFERENCE
    ref = json.loads(ref_path.read_text())
    ctx = joint.old.score.test.prepare(replay)
    baseline, full_fit, models = stable.load(lock)
    early = ctx[4]["internal"]
    rows = {}
    samples = []
    profiles = {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        pred, audit = forecasts(
            replay, ctx, stop, raw, weights, baseline, full_fit, models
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
        "run": 2560,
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
