"""R4837–4852. Apply the registered reply odds to three archived predictors."""

import json

import numpy as np
import rtm_carry_online_budget_reply_odds as odds
import rtm_carry_online_budget_short_trial as trial
import rtm_carry_online_budget_short_value as value
import torch

score = trial.score
forecast = score.forecast
ARMS = forecast.CANDIDATES
METHODS = (
    *forecast.METHODS[:8],
    "original",
    "originalDirect",
    "originalOff",
    "originalF",
    "opposite",
    "binary",
    "current",
)
SEEDS = (485201, 485202)
ENVS = ("usual", "shifted")


def inputs(i, doc):
    with np.load(value.path(i)) as z:
        assert int(z["panel"]) == i and str(z["registration"]) == value.REG
        assert z["audit"].shape == (256, 2) and z["audit"].max() < 1e-10
        for key, source in [
            ("inputs", value.pred.inputs.path),
            ("scores", value.pred.output),
            ("crossed", value.pred.crossed),
        ]:
            assert str(z[key]) == value.pred.sha(source(i))
        prob, q0, q1 = z["values"]
    s = doc["steps"]
    hit = ((doc["flips"] >> 5) & 1).astype(bool)
    live = np.arange(64) >= (s[:, 5] + 2)[:, None, None]
    a, b = doc["one"], doc["two"]
    np.testing.assert_allclose(
        a, np.where(live, (1 - prob) * q0 + prob * q1, a), atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        b, np.where(live, np.where(hit[..., None], q1, q0), a), atol=1e-10, rtol=0
    )
    assert not np.where(live, 0, prob + q0 + q1).any()
    return prob, prob * (1 - prob) * (q1 - q0) ** 2


def changes(doc, t, prob):
    steps = doc["steps"]
    u, v = steps[:, 5] + 2, steps[:, 6]
    a = doc["one"][t]
    scale, reverse, binary, now = odds.scaling(prob, doc["flips"], u, v)
    for seed in range(5):
        raw = forecast.forecasts(doc, t, seed)[:, :8] - a
        assert not raw[:, 7].any()
        result = np.concatenate(
            [
                scale * raw,
                raw[:, [0, 1, 2, 6]],
                raw[:, :1] * np.stack([reverse, binary, now]),
            ],
            axis=1,
        )
        assert result.shape == (3, 15, 256, 9, 64)
        assert (
            np.max(abs(np.where(np.arange(64) < u[:, None, None], result, 0))) < 1e-13
        )
        yield result


def evaluate(i, doc, labels, ref):
    y, masks = labels
    prob, var = inputs(i, doc)
    rows = {}
    columns = [[], []]
    errors = []
    for t, name in enumerate(forecast.SCHEDULES):
        a = doc["one"][t]
        b = doc["two"][t]
        weight = doc["prob"][t]
        residual = y[:, None] - a
        gain = np.zeros((3, 15, 256, 9, 64))
        for step in changes(doc, t, prob[t]):
            pred = a + step
            assert pred.min() > -1e-12 and pred.max() < 1 + 1e-12
            size, err = value.factor.panel.prefix.audit(
                np.moveaxis(pred.reshape(45, 256, 9, 64), 0, -1),
                doc["steps"],
                doc["flips"],
            )
            assert size > 0 and err < 1e-10
            exact = residual**2 - (y[:, None] - pred) ** 2
            errors.append(float(abs(exact - step * (2 * residual - step)).max()))
            gain += exact / 5
        d = b - a
        terms = np.stack(
            [
                var[t],
                d * d - var[t],
                2 * (y[:, None] - b) * d,
                residual**2 - (y[:, None] - b) ** 2,
            ]
        )
        errors.append(float(abs(terms[:3].sum(0) - terms[3]).max()))
        for j, env in enumerate(ENVS):
            sl = slice(j * 128, j * 128 + 128)
            total = (gain[:, :, sl] * weight[sl, :, None]).sum(-2)
            pieces = (terms[:, sl] * weight[sl, :, None]).sum(-2)
            for part, mask in masks.items():
                key = f"{env}/{name}/{part}"
                m = mask[sl]
                r = total[:, :, m].mean(-1)
                rows[key] = {
                    "means": r.tolist(),
                    "terms": pieces[:, m].mean(-1).tolist(),
                }
                for k, model in enumerate(ARMS):
                    old = ref["panels"][i]["rows"][key]["mean"][model]
                    errors.extend(
                        abs(r[k, 8 + h] - old[field])
                        for h, field in enumerate(
                            ("internal", "direct", "relationOff", "F")
                        )
                    )
            blocks = []
            for h in range(sl.start, sl.stop, 32):
                block = slice(h, h + 32)
                means = gain[:, :, block].mean(-1)
                diff = (means[:, :1] - means[:, 1:]).reshape(42, 32, 9)
                e = doc["error"][t, block]
                data = score.joint.group(e, diff, weight[block]).T
                errors.append(float(abs(data - score.checks.pairs(e, diff)).max()))
                blocks.append(data)
            columns[j].append(np.concatenate(blocks))
    assert len(rows) == 24 and max(errors) < 2e-14
    return {"rows": rows, "maxError": float(max(errors))}, np.stack(
        [np.column_stack(block) for block in columns]
    )


def aggregate(panels, series):
    values = np.stack(series)
    assert values.shape == (4, 2, 128, 84)
    draws = []
    names = []
    pts = []
    for j, env in enumerate(ENVS):
        data = values[:, j].reshape(512, 84)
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
            for x in ("means", "terms")
        }
        for k in panels[0]["rows"]
    }
    point = np.array(pts)
    samples = np.column_stack(draws)
    assert samples.shape == (20000, 168) and len(set(names)) == 168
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
        assert len(targets) == 56 and len(guards) == 20
        count = sum(x is not None and x > 0 for x in targets)
        losses = [sum(r[h] < 0 for r in guards) for h in range(len(METHODS))]
        decisions[c] = {
            "losses": losses,
            "positive": count,
            "pass": count == 56 and losses[0] == 0,
        }
    return {"means": avg, "critical": critical, "tests": tests, "decisions": decisions}


def report():
    assert value.pred.sha(value.TRIAL) == value.LOCK
    ref = json.loads(value.TRIAL.read_text())
    items, key, docs = trial.seal.load()
    head, files, labels = trial.outcomes(items, key)
    assert key == ref["seal"] and head == ref["publication"]
    assert {str(k): v for k, v in files.items()} == ref["sources"]
    panels, series = zip(
        *(
            evaluate(i, d, y, ref)
            for i, (d, y) in enumerate(zip(docs, labels, strict=True))
        ),
        strict=True,
    )
    return {
        "registration": value.REG,
        "run": 4852,
        "source": value.LOCK,
        "inputs": [value.pred.sha(value.path(i)) for i in range(4)],
        "seeds": SEEDS,
        "candidates": ARMS,
        "methods": METHODS,
        "panels": panels,
        "draws": 20000,
        **aggregate(panels, series),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
