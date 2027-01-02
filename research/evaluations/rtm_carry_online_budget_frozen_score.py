"""R4124. Paired trials of trust corrections. No acquisition or model fitting."""

import numpy as np
import rtm_carry_online_budget_frozen_forecasts as forecast
import rtm_carry_online_budget_trial_checks as checks
import torch

CANDIDATES = forecast.CANDIDATES
METHODS = forecast.METHODS
SCHEDULES = forecast.SCHEDULES
joint = forecast.old.joint


def independent(doc, t, y):
    # Compute improvements from the response-level quadratic instead of forecasts.
    p, ab, q = [doc[key][t] for key in ("one", "ab", "two")]
    w = doc["prob"][t]
    d = ab + 0.8 * (q - ab) - p
    h, r, k = np.where((d != 0) & (w[:, :, None] > 0))
    u = doc["steps"][h, 5] + 2
    v = doc["steps"][h, 6]
    fresh = (v > u) & (k >= v)
    age = k - np.where(fresh, v, u)
    assert age.min() >= 0
    move = d[h, r, k]
    e = y[h, k] - p[h, r, k]
    b = doc["table"][2 * (age + 64 * fresh) + (move > 0)]
    idx = doc["indices"][fresh.astype(int), t, h, r]
    s = doc["signals"][:, :, :, idx, (move < 0).astype(int)]
    rate = b * (1 - abs(s)) + np.maximum(s, 0)
    # Keep the second moment across orders, not the loss of the ensemble mean.
    out = np.zeros((3, 7, 256, 9, 64))
    out[:, :5, h, r, k] = 2 * e * move * rate.mean(1) - move**2 * (rate**2).mean(1)
    out[:, 5, h, r, k] = 2 * e * move - move**2
    return out


def panel_scores(doc, y, masks):
    assert y.shape == (256, 64) and np.isin(y, [0, 1]).all()
    rows = {}
    columns = [[], []]
    errors = []
    for t, schedule in enumerate(SCHEDULES):
        p = doc["one"][t]
        before = (p - y[:, None]) ** 2
        gains = np.zeros((3, 7, 256, 9, 64))
        for seed in range(5):
            pred = forecast.forecasts(doc, t, seed)
            gains += (before - (pred - y[:, None]) ** 2) / 5
        w = doc["prob"][t]
        assert not gains[:, -1].any()
        valid = w > 0
        gains[:, :, ~valid] = 0
        alternate = independent(doc, t, y)
        errors.append(float(abs(alternate - gains).max()))
        np.testing.assert_array_equal(gains[0, [1, 4]], gains[1, [1, 4]])
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(j * 128, (j + 1) * 128)
            weighted = (gains[:, :, sl] * w[sl, :, None]).sum(3)
            diff = doc["ab"][t] + 0.8 * (doc["two"][t] - doc["ab"][t]) - p
            effective = ((diff != 0) & (w[:, :, None] > 0)).any(1)
            u = doc["steps"][:, 5] + 2
            v = doc["steps"][:, 6]
            later = (v > u)[:, None] & (np.arange(64) >= v[:, None])
            mass = (diff**2 * w[:, :, None]).sum(1)
            for part, flag in masks.items():
                subset = flag[sl]
                assert subset.any()
                cells = weighted[:, :, subset].mean(-1)
                exposure = effective[sl] & subset
                amounts = (mass[sl] * subset).sum(1)
                row = {
                    "count": int(subset.sum()),
                    "active": int(exposure.sum()),
                    "histories": int(exposure.any(1).sum()),
                    "late": int((exposure & later[sl]).sum()),
                    "topShare": float(amounts.max() / amounts.sum())
                    if amounts.sum() > 0
                    else None,
                    "mean": {
                        name: dict(zip(METHODS, val.tolist(), strict=True))
                        for name, val in zip(CANDIDATES, cells, strict=True)
                    },
                }
                rows[f"{env}/{schedule}/{part}"] = row
            blocks = []
            for h in range(sl.start, sl.stop, 32):
                block = slice(h, h + 32)
                effect = gains[:, :, block].mean(-1).reshape(21, 32, 9)
                errs = doc["error"][t, block]
                a = joint.group(errs, effect, w[block])
                b = checks.pairs(
                    errs, alternate[:, :, block].mean(-1).reshape(21, 32, 9)
                )
                errors.append(float(abs(a.T - b).max()))
                blocks.append(a)
            values = np.column_stack(blocks).reshape(3, 7, 128)
            errors.append(float(abs(values.mean(-1) - weighted.mean((2, 3))).max()))
            columns[j].append((values[:, :1] - values[:, 1:]).reshape(18, 128).T)
    assert len(rows) == 24 and max(errors) < 2e-14
    return {"rows": rows, "maxError": max(errors)}, np.stack(
        [np.column_stack(c) for c in columns]
    )


def aggregate(evaluations):
    assert len(evaluations) == 4
    panels, series = zip(*evaluations, strict=True)
    values = np.stack(series)
    assert values.shape == (4, 2, 128, 36)
    samples = []
    labels = []
    points = []
    for j, env in enumerate(("usual", "shifted")):
        x = values[:, j].reshape(512, 36)
        counts = np.random.default_rng(forecast.SEEDS[j]).multinomial(
            32, [1 / 32] * 32, (20000, 16)
        )
        samples.append(counts.reshape(20000, 512) @ x / 512)
        points.extend(x.mean(0))
        labels.extend(
            f"{env}/{s}/{c}/{m}"
            for s in SCHEDULES
            for c in CANDIDATES
            for m in METHODS[1:]
        )
    draws = np.column_stack(samples)
    point = np.array(points)
    assert draws.shape == (20000, 72) and len(set(labels)) == 72
    critical, lower = joint.simultaneous.simultaneous(point, draws)
    se = draws.std(0, ddof=1)
    if lower is not None:
        check = np.percentile(((draws - point) / se).max(1), 95)
        np.testing.assert_allclose(lower, point - check * se, rtol=0, atol=1e-15)
    rows = {
        key: {
            c: {
                m: float(np.mean([p["rows"][key]["mean"][c][m] for p in panels]))
                for m in METHODS
            }
            for c in CANDIDATES
        }
        for key in panels[0]["rows"]
    }
    tests = {}
    for i, key in enumerate(labels):
        env, schedule, c, m = key.split("/")
        source = rows[f"{env}/{schedule}/all"][c]
        assert abs(source["internal"] - source[m] - point[i]) < 1e-15
        tests[key] = {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": None if lower is None else float(lower[i]),
        }
    decisions = {}
    for c in CANDIDATES:
        group = [v for key, v in tests.items() if key.split("/")[2] == c]
        safe = [
            r[c]["internal"] >= 0 for k, r in rows.items() if not k.endswith("/all")
        ]
        assert len(group) == 24 and len(safe) == 20
        count = sum(v["lower"] is not None and v["lower"] > 0 for v in group)
        decisions[c] = {
            "positive": count,
            "protected": sum(safe),
            "pass": count == 24 and all(safe),
        }
    return {
        "candidates": CANDIDATES,
        "methods": METHODS,
        "panels": panels,
        "means": rows,
        "tests": tests,
        "critical": critical,
        "decisions": decisions,
        "transfer": all(decisions[c]["pass"] for c in CANDIDATES[:2]),
    }


def check():
    # Deliberate copies exercise all 72 label positions, never count as fresh evidence.
    doc = forecast.replay()
    port = forecast.port
    y = list(port.score.prior.panels())[2][4]
    masks = list(port.score.study.old.metadata())[2][2]
    panel = panel_scores(doc, y, masks)
    result = aggregate([panel] * 4)
    for s in SCHEDULES:
        key = f"shifted/{s}/change"
        row = panel[0]["rows"][key]
        assert [row[k] for k in ("count", "active", "histories", "late")] == [
            312,
            21,
            5,
            0,
        ]
    print("R3456 structural check", len(result["tests"]), panel[0]["maxError"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
