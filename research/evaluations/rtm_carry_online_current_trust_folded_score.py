"""R2499–2500. Audit the reduction on the registered schedules and all 48 gains."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_trust_folded as folded
import rtm_carry_online_current_trust_joint_score as joint
import torch

prev = joint.prev
score = joint.score
old = joint.old
REFERENCE = "35f256c316a41a02c73a4baa626785142bf4ee6ca36ccfe12e02f2707c363a75"


def decision(errors, speed):
    return bool(
        speed
        and errors["reader"] <= 1e-8
        and errors["weight"] <= 1e-10
        and errors["prediction"] <= 1e-10
        and errors["mean"] <= 1e-12
    )


def load(lock, clock):
    assert folded.model.sha(folded.PATH) == lock
    times = folded.PATH.with_suffix(".json")
    assert folded.model.sha(times) == clock
    doc = json.loads(times.read_text())
    assert (
        doc["source"] == lock
        and doc["threads"] == 4
        and doc["batch"] == 256
        and doc["macs"] == folded.macs()
    )
    t = np.array(doc["seconds"])
    assert t.shape == (2, 6) and np.isfinite(t).all() and t.min() > 0
    np.testing.assert_allclose(doc["ratio"], t[1] / t[0], atol=1e-12, rtol=0)
    assert doc["faster"] == folded.faster(t)
    assert doc["ratioOfMedians"] == float(np.median(t[1]) / np.median(t[0]))
    with np.load(folded.PATH) as f:
        assert str(f["source"]) == folded.SOURCE
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        s = f["scores"]
        e = f["errors"]
        assert e.shape == (8,) and np.isfinite(e).all() and (e >= 0).all()
        assert s.shape == (384, 9, 4, 4) and np.isfinite(s).all()
    return s, e, doc


def analyze(replay, ctx, stop, name, raw, theta, weights, fast, ref):
    pred, _, _ = joint.outputs(replay, ctx, stop, raw, theta, weights)
    x, _, active, b, f = prev.inputs(replay, ctx, stop)
    features = prev.fit.features(x, f - b, True)
    idx = (*np.indices(stop.shape), stop)
    base, compact = [
        np.where(active, joint.predict(v[idx], theta["internal"], features), 0.0)
        for v in (raw["internal"], fast)
    ]
    np.testing.assert_array_equal(b + base * (f - b), pred["internal"])
    result = b + compact * (f - b)
    np.testing.assert_array_equal(result[~active], b[~active])
    count, error = score.trial.prefix.audit(
        np.stack([compact, result], -1), ctx[1], ctx[2]
    )
    assert count > 0 and error < 1e-10
    pred["folded"] = result
    loss, masks = score.trial.review.previous.risks(np.stack(list(pred.values())))
    risk = dict(zip(pred, loss, strict=True))
    r = ref["profiles"][name]
    means = {}
    for k in joint.MAIN:
        for phase in score.TARGET:
            key = f"{name}/{k}/{phase}"
            selected = masks[phase]
            means[key] = float(
                (risk[k] - risk["folded"])[selected].mean() - ref["rows"][key]["mean"]
            )
    for phase in score.PROTECT:
        means[phase] = float(
            (risk["none"] - risk["folded"])[masks[phase]].mean()
            - r["protected"][phase]["mean"]
        )
    means["brier"] = float(risk["folded"].mean() - r["brier"]["internal"])
    return {
        "weight": float(abs(base - compact).max()),
        "prediction": float(abs(pred["internal"] - result).max()),
        "mean": max(map(abs, means.values())),
        "deltas": means,
        "prefixes": count,
        "prefixError": error,
    }


def report(replay, lock, clock):
    raw, theta, weights, _ = joint.verify(folded.SOURCE)
    s, e, times = load(lock, clock)
    np.testing.assert_allclose(abs(s - raw["internal"]).max(), e[6], rtol=0, atol=1e-16)
    path = folded.PATH.with_name("rtm-autoresearch-2494-joint.json")
    assert folded.model.sha(path) == REFERENCE
    ref = json.loads(path.read_text())
    ctx = old.score.test.prepare(replay)
    early = ctx[4]["internal"]
    profiles = {
        name: analyze(replay, ctx, stop, name, raw, theta, weights, s, ref)
        for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3)))
    }
    errors = {
        key: max(v[key] for v in profiles.values())
        for key in ("weight", "prediction", "mean")
    }
    errors["reader"] = float(e.max())
    return {
        "run": 2500,
        "source": lock,
        "clock": clock,
        "reference": REFERENCE,
        "profiles": profiles,
        "errors": errors,
        "readerChecks": e.tolist(),
        "speed": times["faster"],
        "pass": decision(errors, times["faster"]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        out = report(score.trial.prior.replay(), *sys.argv[1:])
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
