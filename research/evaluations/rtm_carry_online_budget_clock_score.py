"""R4130-4136. Does history-dependent reliance beat its fixed clock-table projection?"""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_frozen_trial as trial
import torch

seal = trial.seal
score = trial.score
clock = seal.clock
forecast = clock.forecast
CANDIDATES = forecast.CANDIDATES
CONTRASTS = ("internal", "direct", "difference")
FIELDS = (
    "actualVsFirst",
    "fixedVsFirst",
    "net",
    "more",
    "less",
    "local",
    "drift",
    "alignment",
    "dispersion",
)
PRIMARY = forecast.ROOT / "rtm-autoresearch-4124-frozen-trial.json"


def effects(doc, y, table, t):
    geo = clock.geometry(doc, t)
    a, d, cell, mass, _ = geo
    target = y[:, None, :]
    baseline = (a - target) ** 2
    # The last four fields below are retrospective diagnostics only.
    result = np.zeros((len(FIELDS), 3, 2, 256, 9, 64))
    quadratic = np.zeros_like(result[0])
    errors = []
    for seed in range(5):
        rate, pred = clock.adaptive(doc, t, seed, geo)
        fixed = table[t, seed][:, :, cell]
        proxy = a + fixed * d
        actual_loss = (pred - target) ** 2
        proxy_loss = (proxy - target) ** 2
        gain = proxy_loss - actual_loss
        quadratic += (rate - fixed) * d * (2 * (target - a) - (rate + fixed) * d) / 5
        result[0] += (baseline - actual_loss) / 5
        result[1] += (baseline - proxy_loss) / 5
        result[2] += gain / 5
        result[3] += np.where(rate > fixed, gain, 0) / 5
        result[4] += np.where(rate < fixed, gain, 0) / 5
        for sl in (slice(0, 128), slice(128, 256)):
            block = tuple(x[sl] for x in geo)
            r = rate[:, :, sl]
            new, _ = clock.project(cell[sl], mass[sl], r, doc["table"])
            errors.append(clock.check_projection(block, r, pred[:, :, sl], new))
            center = a[sl] + new[:, :, cell[sl]] * d[sl]
            local_loss = (center - target[sl]) ** 2
            step = pred[:, :, sl] - center
            result[5, :, :, sl] += (local_loss - actual_loss[:, :, sl]) / 5
            result[6, :, :, sl] += (proxy_loss[:, :, sl] - local_loss) / 5
            result[7, :, :, sl] += 2 * step * (target[sl] - center) / 5
            result[8, :, :, sl] += step**2 / 5
    delta = result[2]
    for other in (
        quadratic,
        result[0] - result[1],
        result[3] + result[4],
        result[5] + result[6],
        result[7] - result[8] + result[6],
    ):
        np.testing.assert_allclose(delta, other, atol=2e-15, rtol=0)
    np.testing.assert_array_equal(result[:, 0, 1], result[:, 1, 1])
    assert not np.where(d == 0, delta, 0).any()
    return result, quadratic, max(errors)


def contrasts(x):
    # (..., candidate, reader) -> (..., candidate, contrast)
    return np.concatenate((x, x[..., :1] - x[..., 1:]), -1)


def evaluate(doc, y, masks, table, reference):
    assert y.shape == (256, 64) and np.isin(y, (0, 1)).all()
    rows = {}
    errors = []
    series = [[], []]
    for t, s in enumerate(forecast.SCHEDULES):
        values, other, err = effects(doc, y, table, t)
        errors.append(err)
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(128 * j, 128 * j + 128)
            weighted = (values[:, :, :, sl] * doc["prob"][t, sl, :, None]).sum(-2)
            for part, mask in masks.items():
                key = f"{env}/{s}/{part}"
                assert mask[sl].any()
                x = weighted[:, :, :, mask[sl]].mean(-1)
                for i, c in enumerate(CANDIDATES):
                    for m, method in enumerate(CONTRASTS[:2]):
                        assert (
                            abs(reference[key]["mean"][c][method] - x[0, i, m]) < 1e-15
                        )
                rows[key] = x.tolist()
            blocks = []
            for h in range(sl.start, sl.stop, 32):
                b = slice(h, h + 32)
                e = doc["error"][t, b]
                raw = values[2, :, :, b].mean(-1).reshape(6, 32, 9)
                calc = other[:, :, b].mean(-1).reshape(6, 32, 9)
                u = score.joint.group(e, raw, doc["prob"][t, b]).T
                v = score.checks.pairs(e, calc)
                np.testing.assert_allclose(u, v, rtol=0, atol=2e-14)
                blocks.append(u)
            estimates = np.concatenate(blocks).reshape(128, 3, 2)
            np.testing.assert_allclose(
                estimates.mean(0), weighted[2].mean((-2, -1)), rtol=0, atol=1e-15
            )
            series[j].append(contrasts(estimates).reshape(128, 9))
        del values, other
    return {"rows": rows, "projectionMaxError": max(errors)}, np.stack(
        [np.column_stack(q) for q in series]
    )


def aggregate(evaluations):
    assert len(evaluations) == 4
    panels, series = zip(*evaluations, strict=True)
    data = np.stack(series)
    assert data.shape == (4, 2, 128, 18)
    keys = list(panels[0]["rows"])
    assert len(keys) == 24
    means = {k: np.mean([p["rows"][k] for p in panels], axis=0) for k in keys}
    names, points, draws = [], [], []
    for j, env in enumerate(("usual", "shifted")):
        x = data[:, j].reshape(512, 18)
        counts = np.random.default_rng(clock.SEEDS[j]).multinomial(
            32, [1 / 32] * 32, (20000, 16)
        )
        samples = counts.reshape(20000, 512) @ x / 512
        np.testing.assert_allclose(
            samples,
            sum(counts[:, i] @ a for i, a in enumerate(np.split(x, 16))) / 512,
            atol=1e-15,
            rtol=0,
        )
        draws.append(samples)
        points.extend(x.mean(0))
        for s in forecast.SCHEDULES:
            names.extend(f"{env}/{s}/{c}/{m}" for c in CANDIDATES for m in CONTRASTS)
            np.testing.assert_allclose(
                points[len(names) - 9 : len(names)],
                contrasts(means[f"{env}/{s}/all"][2]).ravel(),
                atol=1e-15,
                rtol=0,
            )
    point = np.array(points)
    samples = np.column_stack(draws)
    assert samples.shape == (20000, 36) and len(set(names)) == 36
    critical, lower = score.joint.simultaneous.simultaneous(point, samples)
    se = samples.std(0, ddof=1)
    if lower is not None:
        q = np.percentile(((samples - point) / se).max(1), 95)
        np.testing.assert_allclose(lower, point - se * q, rtol=0, atol=1e-15)
    tests = {
        key: {
            "mean": float(point[i]),
            "se": float(se[i]),
            "lower": None if lower is None else float(lower[i]),
        }
        for i, key in enumerate(names)
    }
    decisions = {}
    for c in CANDIDATES:
        group = [
            v
            for k, v in tests.items()
            if k.split("/")[2] == c and not k.endswith("/direct")
        ]
        assert len(group) == 8
        count = sum(v["lower"] is not None and v["lower"] > 0 for v in group)
        decisions[c] = {"positive": count, "pass": count == 8}
    return {
        "axes": [FIELDS, CANDIDATES, CONTRASTS[:2]],
        "panels": panels,
        "means": {k: v.tolist() for k, v in means.items()},
        "tests": tests,
        "critical": critical,
        "decisions": decisions,
        "positive": sum(
            v["lower"] is not None and v["lower"] > 0 for v in tests.values()
        ),
    }


def check():
    doc = forecast.replay()
    table = clock.read()
    port = forecast.port
    y = list(port.score.prior.panels())[2][4]
    masks = list(port.score.study.old.metadata())[2][2]
    ref = score.panel_scores(doc, y, masks)[0]
    value = evaluate(doc, y, masks, table, ref["rows"])
    stats = aggregate([value] * 4)
    assert len(stats["tests"]) == 36
    # A reader constrained to the original R3880 response cannot add local value.
    blank = {**doc, "signals": np.zeros_like(doc["signals"])}
    fixed = np.broadcast_to(blank["table"], table.shape)
    x, _, _ = effects(blank, y, fixed, 0)
    assert abs(x[2:]).max() < 2e-13
    print(
        "R3456 structural check",
        len(stats["tests"]),
        value[0]["projectionMaxError"],
        abs(x[2:]).max(),
    )


def report():
    items, key, docs = seal.load()
    head, sources, panels = trial.outcomes(items, key)
    primary = json.loads(PRIMARY.read_text())
    assert primary["seal"] == key and primary["publication"] == head
    assert primary["sources"] == {str(k): v for k, v in sources.items()}
    table = clock.read()
    results = [
        evaluate(d, *p, table, r["rows"])
        for d, p, r in zip(docs, panels, primary["panels"], strict=True)
    ]
    return {
        "run": 4136,
        "registration": clock.REGISTER,
        "seal": key,
        "publication": head,
        "primary": seal.sha(PRIMARY),
        "table": seal.sha(clock.PATH),
        "draws": 20000,
        "seeds": clock.SEEDS,
        "histories": 1024,
        "requests": 65536,
        **aggregate(results),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        check()
    else:
        print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
