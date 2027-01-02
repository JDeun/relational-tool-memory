"""R2686–2688. Compare fixed monotone schedules on the development histories."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_isotonic_fit as fit
import torch

gate = fit.gate
REF = "b1f7969613134adfe222375ba635a2adf014d060c2fea78dae416bcdee762fc4"
MAIN = (
    *fit.prev.NAMES[1:],
    "relationOff",
    "full",
    "original",
    "conflict",
    "proportional",
    "pooled",
    "trace_mlp",
)


def mix(f, h, rate):
    assert np.isfinite(rate).all() and np.min(rate) >= 0 and np.max(rate) <= 1
    return np.where(rate == 0, f, np.where(rate == 1, h, f + rate * (h - f)))


def select(raw, p, rates, pooled):
    f = raw["full"]
    flag = gate.conflict(raw["none"], raw["local"], f)
    idx = fit.bins(p)
    out = {k: raw[k] for k in ("full", "none", "trace_mlp")}
    h = raw["internal"]
    out.update(
        original=h,
        conflict=np.where(flag, h, f),
        proportional=mix(f, h, p * flag),
        pooled=mix(f, h, pooled * flag),
    )
    for k, v in {**rates, "relationOff": rates["internal"]}.items():
        out[k] = mix(f, raw[k], v[idx] * flag)
    return out, flag, rates["internal"][idx] * flag


def report(replay, lock):
    rates, pooled = fit.load(lock)
    path = fit.PATH.with_name("rtm-autoresearch-2680-conflict.json")
    assert fit.train.model.sha(path) == REF
    reference = json.loads(path.read_text())
    ctx, data, ref = gate.material(replay, reference["reference"])
    early = ctx[4]["internal"]
    p, audit = fit.activity(ctx[1], ctx[2], True)
    rows, samples, profiles = {}, {}, {}
    for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        raw, _ = gate.prev.forecasts(replay, ctx, stop, data)
        active = gate.prev.run.prev.inputs(replay, ctx, stop)[2]
        pred, flag, strength = select(raw, p, rates, pooled)
        n, err = gate.score.trial.prefix.audit(
            np.stack([flag, strength], -1), ctx[1], ctx[2]
        )
        assert (
            n > 0
            and err < 1e-10
            and not strength[~active].any()
            and not flag[~active].any()
        )
        profile = gate.evaluate(
            ctx, name, active, pred, strength > 0, ref, MAIN, rows, samples
        )
        np.testing.assert_allclose(
            profile["brier"]["conflict"],
            reference["profiles"][name]["brier"]["internal"],
            atol=1e-13,
            rtol=0,
        )
        profile["strength"] = {
            "error": err,
            "prefixes": n,
            "mean": float(np.average(strength, axis=1, weights=fit.train.W).mean()),
        }
        profiles[name] = profile
    return {
        "run": 2688,
        "reference": REF,
        "train": lock,
        "audit": audit,
        **gate.finish(rows, samples, profiles, 60),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(gate.score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
