"""R5124. Paired scoring for the 18 policies over frozen pre-outcome decisions."""

import numpy as np
import rtm_carry_online_budget_wait_forecasts as forecast

score = forecast.archived.score
ENVS = forecast.archived.ENVS
ARMS, METHODS, SEEDS = forecast.CANDIDATES, forecast.METHODS, forecast.SEEDS


def evaluate(i, doc, labels, record, values):
    y, masks = labels
    prob, _ = forecast.inputs(i, doc)
    weights = forecast.coefficients(i)
    rows = {}
    columns = [[], []]
    errors = []
    hashes = []
    for t, name in enumerate(forecast.SCHEDULES):
        a = doc["one"][t]
        weight = doc["prob"][t]
        residual = y[:, None] - a
        gain = np.zeros((3, 18, 256, 9, 64))
        for step in forecast.changes(doc, t, prob[t], values, weights):
            pred = a + step
            hashes.append(forecast.raw.digest(pred))
            assert hashes[-1] == record["hashes"][len(hashes) - 1]
            exact = residual**2 - (y[:, None] - pred) ** 2
            errors.append(float(abs(exact - step * (2 * residual - step)).max()))
            gain += exact / 5
        assert not gain[:, METHODS.index("first")].any()
        for j, env in enumerate(ENVS):
            sl = slice(j * 128, j * 128 + 128)
            total = (gain[:, :, sl] * weight[sl, :, None]).sum(-2)
            for part, mask in masks.items():
                key = f"{env}/{name}/{part}"
                assert mask[sl].sum() > 0
                rows[key] = {
                    "count": int(mask[sl].sum()),
                    "means": total[:, :, mask[sl]].mean(-1).tolist(),
                }
            blocks = []
            for h in range(sl.start, sl.stop, 32):
                block = slice(h, h + 32)
                means = gain[:, :, block].mean(-1)
                diff = (means[:, :1] - means[:, 1:]).reshape(51, 32, 9)
                e = doc["error"][t, block]
                data = score.joint.group(e, diff, weight[block]).T
                errors.append(float(abs(data - score.checks.pairs(e, diff)).max()))
                blocks.append(data)
            columns[j].append(np.concatenate(blocks))
    assert len(hashes) == 10 and hashes == record["hashes"]
    assert len(rows) == 24 and max(errors) < 2e-14
    return {"rows": rows, "maxError": float(max(errors))}, np.stack(
        [np.column_stack(block) for block in columns]
    )


def aggregate(panels, series):
    values = np.stack(series)
    assert values.shape == (4, 2, 128, 102)
    draws = []
    names = []
    pts = []
    for j, env in enumerate(ENVS):
        data = values[:, j].reshape(512, 102)
        ns = np.random.default_rng(SEEDS[j]).multinomial(32, [1 / 32] * 32, (20000, 16))
        draws.append(ns.reshape(20000, 512) @ data / 512)
        pts.extend(data.mean(0))
        names.extend(
            f"{env}/{s}/{c}/{m}"
            for s in forecast.SCHEDULES
            for c in ARMS
            for m in METHODS[1:]
        )
    avg = {
        k: {
            x: np.mean([p["rows"][k][x] for p in panels], axis=0).tolist()
            for x in ("means",)
        }
        for k in panels[0]["rows"]
    }
    point = np.array(pts)
    samples = np.column_stack(draws)
    assert samples.shape == (20000, 204) and len(set(names)) == 204
    critical, lower = score.joint.simultaneous.simultaneous(point, samples)
    se = samples.std(0, ddof=1)
    tests = {}
    for j, name in enumerate(names):
        env, s, c, m = name.split("/")
        row = avg[f"{env}/{s}/all"]["means"][ARMS.index(c)]
        assert abs(row[0] - row[METHODS.index(m)] - point[j]) < 1e-15
        tests[name] = {
            "mean": float(point[j]),
            "se": float(se[j]),
            "lower": None if lower is None else float(lower[j]),
        }
    decisions = {}
    for j, c in enumerate(ARMS):
        targets = [v["lower"] for k, v in tests.items() if k.split("/")[2] == c]
        guards = [v["means"][j] for k, v in avg.items() if not k.endswith("/all")]
        assert len(targets) == 68 and len(guards) == 20
        count = sum(x is not None and x > 0 for x in targets)
        losses = [sum(r[h] < -1e-14 for r in guards) for h in range(len(METHODS))]
        worst = [max(0.0, -min(r[h] for r in guards)) for h in range(len(METHODS))]
        decisions[c] = {
            "worst": worst,
            "lowerWorstThanImmediate": worst[0]
            < worst[METHODS.index("immediate")] - 1e-14,
            "wins": {
                m: sum(
                    v["means"][j][0] > v["means"][j][h] + 1e-14
                    for k, v in avg.items()
                    if k.endswith("/all")
                )
                for h, m in enumerate(METHODS)
                if h > 0
            },
            "losses": losses,
            "positive": count,
            "pass": count == 68 and losses[0] == 0,
        }
    return {"means": avg, "critical": critical, "tests": tests, "decisions": decisions}
