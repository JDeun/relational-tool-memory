"""R2743. Exact Brier gain limits with a shared binary target per request."""

import json

import numpy as np
import rtm_carry_online_current_boundary_trial as trial

frozen = trial.frozen
PATH = frozen.PATH.with_name("rtm-autoresearch-2743-limits.json")


def limits(p, q, w):
    assert p.shape == q.shape and p.ndim == 3 and p.shape[1] == len(w)
    assert np.min(w) >= 0 and abs(sum(w) - 1) < 1e-12
    assert min(p.min(), q.min()) >= -1e-12 and max(p.max(), q.max()) <= 1 + 1e-12

    def avg(x):
        return np.einsum("hpt,p->ht", x, w)

    diff = q - p
    zero = avg(diff * (q + p))
    one = zero - 2 * avg(diff)
    low, high = np.minimum(zero, one).mean(), np.maximum(zero, one).mean()
    for edge, y in ((low, one < zero), (high, one > zero)):
        v = y[:, None, :].astype(float)
        actual = np.average((q - v) ** 2 - (p - v) ** 2, axis=1, weights=w).mean()
        assert abs(actual - edge) < 1e-13
    return {
        "low": float(low),
        "high": float(high),
        "width": float(max(abs(low), abs(high))),
        "shift": float(avg(abs(diff)).mean()),
        "marginal": float(abs(avg(diff)).mean()),
    }


def report():
    rows = {}
    with np.load(frozen.PATH) as a:
        predictions = a["forecast"]
        assert tuple(a["names"]) == frozen.NAMES
        assert tuple(a["schedules"]) == frozen.SCHEDULES
    small, larger = 0, 0
    for i, env in enumerate(("usual", "shifted")):
        for t, schedule in enumerate(frozen.SCHEDULES):
            d = dict(
                zip(
                    frozen.NAMES,
                    predictions[t, :, 128 * i : 128 * (i + 1)],
                    strict=True,
                )
            )
            ref = limits(d["full"], d["none"], trial.W)
            assert ref["width"] > 0
            result = {"reference": ref}
            for name in (*frozen.CANDIDATES, "neutral"):
                off, alt = (
                    ("neutralOff", "neutralDirect")
                    if name == "neutral"
                    else ("relationOff", name + "-fast")
                )
                data = {
                    k: limits(d[name], d[k], trial.W)
                    for k in (off, alt, "full", "none")
                }
                data["ratio"] = data[off]["width"] / ref["width"]
                if name != "neutral":
                    small += int(data["ratio"] < 0.01)
                result[name] = data
            larger += int(result["neutral"]["ratio"] > result["internal"]["ratio"])
            rows[f"{env}/{schedule}"] = result
    return {
        "run": 2743,
        "forecast": trial.seal.sha(frozen.PATH),
        "rows": rows,
        "belowOnePercent": small,
        "largerNeutral": larger,
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
