"""R1079. Exact hindsight limit with one permanent signed repair per history."""

import numpy as np
import rtm_age_confirm_score as study
import torch


def best(delta, times):
    count, slots, steps = delta.shape
    assert times.shape == (count, slots)
    assert np.all((0 <= times) & (times < steps)) and np.isfinite(delta).all()
    suffix = delta[..., ::-1].cumsum(-1)[..., ::-1] / steps
    arrival = np.take_along_axis(suffix, times[..., None], axis=-1)[..., 0]
    last = np.take_along_axis(suffix, times.max(1)[:, None, None], axis=-1)[..., 0]
    any_time = np.where(np.arange(steps) >= times[..., None], suffix, 0.0)
    vals = {
        "arrival": arrival.max(1).clip(min=0),
        "fourth": last.max(1).clip(min=0),
        "any": any_time.max((1, 2)).clip(min=0),
    }
    assert np.all(vals["any"] >= np.maximum(vals["arrival"], vals["fourth"]) - 1e-12)
    return vals


def report():
    ref, corrected, altered, plans, profiles = study.load()
    times = plans["immediate"][1]
    panels = {}
    for k, (no, yes, gains, _) in study.deltas(ref, corrected, plans).items():
        sl = slice(128) if k == "pairs" else slice(128, None)
        bounds = best(no[:, None, :] - yes, times[sl])
        assert np.all(bounds["any"][~altered[sl].any(-1)] == 0)
        for key, gain in gains.items():
            policy = "arrival" if key in ("immediate", "randomArrival") else "fourth"
            assert np.all(gain.mean(1) <= bounds[policy] + 1e-12)
        baselines = {
            name: float(gains[name].mean())
            for name in ("none", "randomArrival", "delay", "posterior")
        }
        limits = {
            mode: {
                key: float(value.mean() - base + 1e-12)
                for key, base in baselines.items()
            }
            for mode, value in bounds.items()
        }
        maxgain = min(limits["any"].values())
        panels[k] = {
            "baselines": baselines,
            "upper": limits,
            "strongest": max(baselines, key=baselines.get),
            "upperVsStrongest": maxgain,
            "below": maxgain < 0.0005,
            "scopes": {k: v.tolist() for k, v in bounds.items()},
        }
    return {
        "run": 1079,
        "newTargets": 0,
        "heldTargets": 12288,
        "source": study.LOCK,
        "profiles": profiles,
        "panels": panels,
        "closeTimingOnly": any(p["below"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    study.verified.b.decoder.print_report(report())
