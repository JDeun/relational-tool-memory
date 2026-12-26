"""R5274. Oracle envelopes for fixed three-order predictions on the R5124 archive."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_binding_outcome as outcome
import torch

centered = outcome.centered
prior, f, run, archive = centered.prior, outcome.f, outcome.run, outcome.archive
REG = "3b125fdcc9cc8c67eb3ef99a30f48af59902a030"
ARCHIVE = run.pred.ROOT / "rtm-autoresearch-5267-cause-repair-score.json"
LOCK = "c8ed44fb869c12a100b4fd92f195e0db7ccfb125c63c7b0daeb70bfbedc40648"
SEEDS = (527401, 527402)
DRAWS = 20000
METRICS = ("intact", "segment", "request", "odds")


def envelope(y, rows, late):
    assert rows.shape[0] == 3 and np.isin(y, (0, 1)).all()
    assert rows.min() >= 0 and rows.max() <= 1
    err = (y - rows) ** 2
    floor = np.min(err, axis=0)
    nearest = np.where(y == 1, rows.max(0), rows.min(0))
    np.testing.assert_array_equal(floor, (y - nearest) ** 2)
    best = np.zeros_like(floor)
    for stage in (late, ~late):
        opt = np.where(stage, err, 0.0).sum(-1).argmin(axis=0)
        chosen = np.take_along_axis(err, opt[None, ..., None], axis=0)[0]
        best += np.where(stage, chosen, 0.0)
    assert (best >= floor).all()
    assert (best.mean(-1) - err.mean(-1)).max() < 1e-14
    return np.stack((err[0], best, floor), axis=1)


def paired(doc, t, prob, values, weights, result, j):
    one = doc["one"][t]
    _, late = prior.inc.phases(doc["steps"])
    a = prior.MODELS[j]
    coeff = {(b, name): weights[a, name] for b in range(3) for name in run.KINDS}
    groups = []
    for r in (1, 2):
        clock, joined = prior.join(doc["indices"], result[0, j], result[r, j])
        altered = {**doc, "indices": clock, "signals": joined}
        groups.append(
            np.stack(
                [item[:, :2] for item in prior.changes(altered, t, prob, values, coeff)]
            )
        )
    for k, (odds, raw) in enumerate(
        outcome.proposals(doc, t, prob, values, weights, result, j)
    ):
        delta = []
        for r, group in enumerate(groups):
            wrong, partial, clean = group[k] + one
            np.testing.assert_array_equal(raw[r + 1, :2], wrong)
            np.testing.assert_array_equal(raw[0, :2], clean)
            delta.append(
                (partial[0], prior.repair(late, clean, wrong, partial, clean)[0])
            )
        yield odds, raw[:, :2], delta


def panel(i, doc, labels, values, result):
    prob, _ = f.inputs(i, doc)
    weights = f.coefficients(i)
    y, masks = labels
    target = y[:, None]
    _, late = prior.inc.phases(doc["steps"])
    rows = {}
    sides = []
    for t, schedule in enumerate(f.SCHEDULES):
        one = doc["one"][t]
        means = np.zeros((2, 2, 4, 256, 9, 64))
        terms = np.zeros((2, 2, 256, 9))
        for j in range(2):
            for seed, (odds, raw, delta) in enumerate(
                paired(doc, t, prob[t], values, weights, result, j)
            ):
                loss = envelope(target, raw, late)
                means[j, :, :3] += ((target - one) ** 2 - loss) / 5
                means[j, :, 3] += ((target - one) ** 2 - (target - odds) ** 2) / 5
                clean = (target - raw[0, 0]) ** 2
                for r, (partial, corrected) in enumerate(delta):
                    terms[j, 0] += (
                        ((target - raw[r + 1, 0]) ** 2 - clean).mean(-1)
                    ) / 10
                    terms[j, 1] += (
                        ((target - partial) ** 2 - (target - corrected) ** 2).mean(-1)
                    ) / 10
            assert seed == 4
        w = doc["prob"][t]
        for e, env in enumerate(centered.ENVS):
            sl = slice(128 * e, 128 * (e + 1))
            scores = (means[:, :, :, sl] * w[sl, :, None]).sum(-2)
            for part, mask in masks.items():
                rows[f"{env}/{schedule}/{part}"] = (
                    scores[:, :, :, mask[sl]].mean(-1).tolist()
                )
        pieces = []
        for h in range(0, 256, 32):
            sl = slice(h, h + 32)
            data = terms[:, :, sl].reshape(4, 32, 9)
            s = prior.inc.s.score
            e = doc["error"][t, sl]
            block = s.joint.group(e, data, w[sl]).T
            np.testing.assert_allclose(
                block, s.checks.pairs(e, data), atol=2e-14, rtol=0
            )
            pieces.append(block.reshape(32, 2, 2))
        sides.append(np.concatenate(pieces))
    assert len(rows) == 24
    return rows, np.stack(sides, axis=1).reshape(2, 128, 2, 2, 2)


def summarize(rows, series):
    baseline = json.loads(ARCHIVE.read_text())["results"]
    averages = {k: np.mean([row[k] for row in rows], axis=0) for k in rows[0]}
    keys = [f"{env}/{t}/all" for env in centered.ENVS for t in f.SCHEDULES]
    points = []
    draws = []
    for e, seed in enumerate(SEEDS):
        x = series[:, e].reshape(512, -1)
        counts = np.random.default_rng(seed).multinomial(32, [1 / 32] * 32, (DRAWS, 16))
        points.append(x.mean(0).reshape(2, 2, 2))
        draws.append((counts.reshape(DRAWS, 512) @ x / 512).reshape(DRAWS, 2, 2, 2))
    mu = np.concatenate(points)
    samples = np.concatenate(draws, axis=1)
    mu = np.concatenate((mu, mu.mean(0, keepdims=True)))
    samples = np.concatenate((samples, samples.mean(1, keepdims=True)), axis=1)
    assert samples.shape == (20000, 5, 2, 2)
    se = samples.std(0, ddof=1)
    valid = (se > 0) & (np.ptp(samples, axis=0) > 0)
    dev = np.divide(abs(samples - mu), se, out=np.zeros_like(samples), where=valid)
    critical = float(np.quantile(dev.max((1, 2, 3)), 0.95, method="higher"))
    errors = []
    result = {}
    bounds = {}
    for j, arm in enumerate(centered.ARMS):
        for i, key in enumerate([*keys, "pooled"]):
            if i < 4:
                record = baseline[key][arm]["internal"]
                errors.extend(
                    abs(mu[i, j] - [record["correctVsWrong"], -record["currentVsBoth"]])
                )
            items = {}
            for k, term in enumerate(("intactVsWrong", "bothVsCurrent")):
                v = float(mu[i, j, k])
                gap = float(critical * se[i, j, k])
                items[term] = {
                    "estimate": v,
                    "lo": v - gap if valid[i, j, k] else None,
                    "hi": v + gap if valid[i, j, k] else None,
                }
            result.setdefault(key, {})[arm] = items
        for m, name in enumerate(run.KINDS):
            for key in keys:
                r = averages[key][j, m]
                errors.append(abs(r[0] - baseline[key][arm][name]["rawGain"]))
                assert r[0] <= r[1] + 1e-14 and r[1] <= r[2] + 1e-14
            bounds[arm + "/" + name] = {
                "segmentBelowOdds": [
                    k
                    for k in keys
                    if averages[k][j, m, 1] < averages[k][j, m, 3] - 1e-14
                ],
                "requestBelowOdds": [
                    k
                    for k in keys
                    if averages[k][j, m, 2] < averages[k][j, m, 3] - 1e-14
                ],
                "requestBelowFirst": [
                    k
                    for k, v in averages.items()
                    if k not in keys and v[j, m, 2] < -1e-14
                ],
            }
    assert max(errors) < 1e-13
    return {
        "maxError": float(max(errors)),
        "critical": critical,
        "valid": int(valid.sum()),
        "results": result,
        "bounds": bounds,
        "means": {k: v.tolist() for k, v in averages.items()},
    }


def report():
    assert run.pred.sha(ARCHIVE) == LOCK
    ref = json.loads((f.ROOT / "rtm-autoresearch-5124-wait-trial.json").read_text())
    entries, key, docs = archive.seal.load()
    assert key == ref["seal"]
    with archive.trial_context():
        head, files, labels = archive.prior.outcomes(entries, key)
    assert (
        head == ref["publication"]
        and {str(k): v for k, v in files.items()} == ref["sources"]
    )
    guards, rows = [], []
    with np.load(run.PATH) as reads, patch.object(f, "value", archive.forecast.value):
        np.testing.assert_array_equal(reads["ordinary"], [6, 0])
        for i, (doc, lab) in enumerate(zip(docs, labels, strict=True)):
            run.check(i, reads)
            values = archive.forecast.duration.verify(i)
            g, r = panel(i, doc, lab, values, reads[f"panel{i}"])
            guards.append(g)
            rows.append(r)
            print(i, file=sys.stderr, flush=True)
    data = np.stack(rows)
    return {
        "run": 5274,
        "registration": REG,
        "reader": run.pred.sha(run.PATH),
        "archive": key,
        "metrics": METRICS,
        "arms": centered.ARMS,
        "seeds": SEEDS,
        "paired": LOCK,
        "kinds": run.KINDS,
        "draws": DRAWS,
        "panels": guards,
        "jack": data.tolist(),
        **summarize(guards, data),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
