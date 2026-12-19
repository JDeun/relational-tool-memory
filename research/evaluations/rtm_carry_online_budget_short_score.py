"""R4540. Paired frozen results and the incremental value of a later read."""

import numpy as np
import rtm_carry_online_budget_short_forecasts as forecast
import rtm_carry_online_budget_trial_checks as checks
import torch

CANDIDATES = forecast.CANDIDATES
METHODS = forecast.METHODS
SCHEDULES = forecast.SCHEDULES
joint = forecast.old.joint


def independent(doc, t, y):
    # Use sparse changes relative to Bb and directly aggregate the first two
    # moments over seeds. Do not evaluate the loss of the mean probability.
    a, b, ab, ba = [doc[key][t] for key in ("one", "two", "ab", "ba")]
    prior = doc["prob"][t]
    h, j, k = np.where(((a != b) | (a != ab) | (a != ba)) & (prior[..., None] > 0))
    ix = h, j, k
    u = doc["steps"][h, 5] + 2
    v = doc["steps"][h, 6]
    assert (k >= u).all()
    late = (v > u) & (k >= v)
    age = k - np.where(late, v, u)
    p, q, inside, outside = [x[ix] for x in (a, b, ab, ba)]
    delta = q - p
    x = inside - q
    w = outside - q
    f = (p - outside) - x
    move = inside + 0.8 * (q - inside) - p
    first = doc["indices"][0, t, h, j]
    current = np.where(late, doc["indices"][1, t, h, j], first)
    c = ((outside - p) + (q - inside)) / 2
    r = ((inside - p) + (q - outside)) / 2
    gate = (c * r < 0) & (abs(c) > 1e-10) & (abs(r) > 1e-10)
    target = y[h, k] - p
    output = np.zeros((3, 11, 256, 9, 64))

    def gain(z):
        return 2 * target * z.mean(1) - (z**2).mean(1)

    for selected, path, location in [
        (slice(None), current, slice(0, 6)),
        (slice(0, 2), first, slice(9, 11)),
    ]:
        scores = doc["signals"][:, :, selected]
        signal = np.tanh(np.take(scores, path, axis=3))
        l, m = np.moveaxis(np.maximum(-signal, 0), -1, 0)
        changes = delta + l * x + m * w + l * m * f
        s = signal[2]
        coef = doc["coef"]
        d = coef + s * np.where(s < 0, coef, 1 - coef)
        changes[2] = delta + np.where(gate, d[..., 0] * x, d[..., 1] * w)
        output[:, location, h, j, k] = gain(changes)
    baseline = doc["table"][2 * (age + 64 * late) + (move > 0)]
    sig = np.tanh(doc["reference"][:, current, (move < 0).astype(int)])
    adjusted = move * (baseline + sig * np.where(sig < 0, baseline, 1 - baseline))
    output[:, 6, h, j, k] = 2 * target * move - move**2
    output[:, 8, h, j, k] = gain(adjusted[None])
    return output


def panel_scores(doc, y, masks):
    assert y.shape == (256, 64) and np.isin(y, [0, 1]).all()
    rows = {}
    columns = [[], []]
    errors = []
    for t, schedule in enumerate(SCHEDULES):
        p = doc["one"][t]
        before = (p - y[:, None]) ** 2
        gains = np.zeros((3, 11, 256, 9, 64))
        for seed in range(5):
            pred = forecast.forecasts(doc, t, seed)
            gains += (before - (pred - y[:, None]) ** 2) / 5
        w = doc["prob"][t]
        assert not gains[:, 7].any()
        gains[:, :, w == 0] = 0
        alternate = independent(doc, t, y)
        errors.append(float(abs(alternate - gains).max()))
        np.testing.assert_array_equal(gains[0, [1, 4, 5, 10]], gains[1, [1, 4, 5, 10]])
        late_gain = gains[:, :2] - gains[:, 9:]
        gains = gains[:, :9]
        alternate = alternate[:, :9]
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(j * 128, (j + 1) * 128)
            weighted = (gains[:, :, sl] * w[sl, :, None]).sum(3)
            late_effect = (late_gain[:, :, sl] * w[sl, :, None]).sum(3)
            diff = doc["ab"][t] + 0.8 * (doc["two"][t] - doc["ab"][t]) - p
            effective = ((diff != 0) & (w[:, :, None] > 0)).any(1)
            u = doc["steps"][:, 5] + 2
            v = doc["steps"][:, 6]
            later = (v > u)[:, None] & (np.arange(64) >= v[:, None])
            assert not late_effect[:, :, ~later[sl]].any()
            mass = (diff**2 * w[:, :, None]).sum(1)
            for part, flag in masks.items():
                subset = flag[sl]
                assert subset.any()
                cells = weighted[:, :, subset].mean(-1)
                exposure = effective[sl] & subset
                amounts = (mass[sl] * subset).sum(1)
                restricted = subset & later[sl]
                all_delta = late_effect[:, :, subset].mean(-1)
                # Retain the denominator even if a protected segment has no late read.
                by_late = (
                    late_effect[:, :, restricted].mean(-1) if restricted.any() else None
                )
                if by_late is not None:
                    errors.append(
                        float(
                            abs(
                                all_delta - by_late * restricted.sum() / subset.sum()
                            ).max()
                        )
                    )
                row = {
                    "count": int(subset.sum()),
                    "active": int(exposure.sum()),
                    "histories": int(exposure.any(1).sum()),
                    "late": int((exposure & later[sl]).sum()),
                    "topShare": float(amounts.max() / amounts.sum())
                    if amounts.sum() > 0
                    else None,
                    "laterCount": int(restricted.sum()),
                    "reread": all_delta.tolist(),
                    "conditional": None if by_late is None else by_late.tolist(),
                    "mean": {
                        name: dict(zip(METHODS, val.tolist(), strict=True))
                        for name, val in zip(CANDIDATES, cells, strict=True)
                    },
                }
                rows[f"{env}/{schedule}/{part}"] = row
            blocks = []
            for h in range(sl.start, sl.stop, 32):
                block = slice(h, h + 32)
                effect = gains[:, :, block].mean(-1).reshape(27, 32, 9)
                errs = doc["error"][t, block]
                a = joint.group(errs, effect, w[block])
                b = checks.pairs(
                    errs, alternate[:, :, block].mean(-1).reshape(27, 32, 9)
                )
                errors.append(float(abs(a.T - b).max()))
                blocks.append(a)
            values = np.column_stack(blocks).reshape(3, 9, 128)
            errors.append(float(abs(values.mean(-1) - weighted.mean((2, 3))).max()))
            columns[j].append((values[:, :1] - values[:, 1:]).reshape(24, 128).T)
    assert len(rows) == 24 and max(errors) < 2e-14
    return {"rows": rows, "maxError": max(errors)}, np.stack(
        [np.column_stack(c) for c in columns]
    )


def aggregate(evaluations):
    assert len(evaluations) == 4
    panels, series = zip(*evaluations, strict=True)
    values = np.stack(series)
    assert values.shape == (4, 2, 128, 48)
    samples = []
    labels = []
    points = []
    for j, env in enumerate(("usual", "shifted")):
        x = values[:, j].reshape(512, 48)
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
    assert draws.shape == (20000, 96) and len(set(labels)) == 96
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
        assert len(group) == 32 and len(safe) == 20
        count = sum(v["lower"] is not None and v["lower"] > 0 for v in group)
        decisions[c] = {
            "positive": count,
            "protected": sum(safe),
            "pass": count == 32 and all(safe),
        }
    reread = {}
    for key in rows:
        z = np.mean([p["rows"][key]["reread"] for p in panels], 0)
        reread[key] = {
            c: {
                "internal": float(v[0]),
                "direct": float(v[1]),
                "difference": float(v[0] - v[1]),
            }
            for c, v in zip(CANDIDATES, z, strict=True)
        }
    return {
        "reread": reread,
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
    # Deliberate copies exercise all 96 label positions, never count as fresh evidence.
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
