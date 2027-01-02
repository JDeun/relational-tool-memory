"""R1126. Exact hindsight envelope for a shared nonnegative correction scale."""

import json

import numpy as np
import rtm_timing_swap_score as old
import torch

study = old.study
score = old.score
b, digest = study.b, study.digest


def optimum(a, c, z):
    # Maximize sum(z*m - m^2), m=min(a*scale,c). A zero step is fixed.
    assert a.shape == c.shape == z.shape and a.size
    assert np.isfinite([a, c, z]).all() and a.min() >= 0 and c.min() >= 0
    nonzero = (a > 0) & (c > 0)
    if not nonzero.any():
        return 0.0, 0.0
    x, h, t = [v[nonzero] for v in (a, c, z)]
    order = np.argsort(h / x, kind="stable")
    x, h, t = [v[order] for v in (x, h, t)]
    points, starts = np.unique(h / x, return_index=True)

    def remaining(v):
        return v[::-1].cumsum()[::-1][starts]

    left = np.r_[0.0, points[:-1]]
    linear = remaining(t * x)
    penalty = remaining(x * x)
    fixed = np.r_[0.0, (t * h - h * h).cumsum()][starts]
    scales = np.clip(linear / (2 * penalty), left, points)
    gains = fixed + scales * (linear - scales * penalty)
    # Include zero explicitly. At and above the last breakpoint all rows saturate.
    candidates = np.r_[0.0, scales, points[-1]]
    values = np.r_[0.0, gains, np.sum(t * h - h * h)]
    i = int(values.argmax())
    alpha = float(candidates[i])
    actual = gain(a, c, z, alpha)
    assert abs(actual - values[i] / a.size) < 1e-12
    return alpha, actual


def gain(a, c, z, alpha):
    d = np.minimum(a * alpha, c)
    return float((d * (z - d)).mean())


def evaluate(p, y, raw, cap, limited):
    sign, a = study.split(raw - p)
    z = 2 * (y - p) * sign
    c = abs(cap - p)
    np.testing.assert_allclose(sign * c, cap - p, atol=1e-12, rtol=0)
    np.testing.assert_allclose(p + sign * np.minimum(a, c), limited, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(p + sign * np.minimum(a * 0, c), p)
    np.testing.assert_allclose(
        p + sign * np.where(a > 0, c, 0), cap, atol=1e-12, rtol=0
    )
    rows = {}
    for i, k in enumerate(score.direct.phases.IDS):
        other = np.arange(3) != i
        args = a[i], c[i], z[i]
        alpha, best = optimum(*args)
        chosen, training = optimum(a[other], c[other], z[other])
        transfer = gain(*args, chosen)
        unit = gain(*args, 1.0)
        endpoint = float(((p[i] - y[i]) ** 2 - (cap[i] - y[i]) ** 2).mean())
        assert best + 1e-12 >= max(0, unit, endpoint, transfer)
        rows[k] = {
            "unit": unit,
            "saturated": endpoint,
            "oracle": best,
            "oracleScale": alpha,
            "transfer": transfer,
            "transferScale": chosen,
            "otherPanelGain": training,
        }
    return rows


def report():
    swap = b.fresh.read(study.PATH)
    assert digest(swap) == old.LOCK
    guard = b.fresh.read(study.guard.PATH)
    assert digest(guard) == study.LIMIT
    path = study.trial.root / "rtm-autoresearch-1115-limit.json"
    assert (
        b.decoder.sha256_file(path)
        == "88d836916a581bda0c6b408155d554e79f3a5d75bf7a679d245bbd70c5a15aae"
    )
    earlier = json.loads(path.read_bytes())
    assert earlier["forecasts"] == study.LIMIT
    _, law = study.trial.read()
    p = law.numpy()[..., 1].sum(-1).reshape(*study.trial.replay.shape)
    _, _, _, y, _, _ = score.direct.load()
    all_rows = {}
    for run, lock in score.LOCKS.items():
        doc = b.fresh.read(study.trial.archive(run))
        assert digest(doc) == lock
        for n, r in doc["predictions"].items():
            if not n.endswith("_both"):
                continue
            name = f"r{run}_{n}"
            all_rows[name] = evaluate(
                p,
                y,
                np.asarray(r),
                np.array(swap["predictions"][name + "_full"]),
                np.asarray(guard["predictions"][name + "_direction"]),
            )
    assert len(all_rows) == 7
    refs = {k: v for k, v in all_rows.items() if "canonical" in k}
    assert len(refs) == 4
    results = {}
    for model in study.models:
        k = study.key(model)
        panels = earlier["rows"][k]["panels"]
        outcomes = {}
        for panel, row in all_rows[k].items():
            ref = panels[str(panel)]
            assert abs(row["unit"] - ref["gain"]) < 1e-12
            strongest = ref["gain"] - min(ref["margins"].values())
            name = max(refs, key=lambda n: refs[n][panel]["oracle"])
            value = refs[name][panel]["oracle"]
            gap = row["oracle"] - strongest
            outcomes[panel] = {
                "priorBest": strongest,
                "bestDirectOracle": name,
                "originalVsDirectOracle": row["unit"] - value,
                "ceilingVsPriorBest": gap,
                "possible": gap >= 0.0005,
            }
        results[model] = {
            "panels": outcomes,
            "possible": all(v["possible"] for v in outcomes.values()),
        }
    return {
        "run": 1126,
        "raw": old.LOCK,
        "heldTargets": int(y.size),
        "newTargets": 0,
        "models": results,
        "scales": all_rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
