"""Estimate the correction to the table's one-step value by randomized trials."""

import json

import numpy as np
import rtm_repair_memodaydory_crystalfernauk as c

SEEDS = range(278301001, 278301009)


def develop(first, weights, model, n=16):
    samples = []
    for i, seed in enumerate(range(first, first + n)):
        params = c.j.h.fit(seed)
        for k in range(8):
            arm = int(c.a.stream(seed, 103, k).integers(2))
            kind = c.u.KINDS[(i + k) % 4]
            path = c.run(
                seed, k, kind, (i + k) % 8 >= 4, params, weights, model, arm, False
            )
            c.grade(seed, k, kind, path)
            t = path["when"]
            hits = [
                int(row[4][c.rank(pred["memory"])] == row[1].checked)
                for row, pred in path["logs"][t : t + 4]
            ]
            q = path["detail"]["values"][arm]
            diff = sum(hits)
            targets = (
                np.array([diff - q - 2, diff - 8 / 3, hits[0] - q]) * 2 * (2 * arm - 1)
            )
            samples.append((path["detail"]["x"], targets, arm))
    return samples


def fit(samples):
    x, y, arms = map(np.stack, zip(*samples, strict=True))
    assert set(arms) == {0, 1}
    assert x.shape == (len(samples), 12)

    def regress(k):
        half = x[:, :k]
        return np.linalg.solve(half.T @ half + 64 * np.eye(k), half.T @ y)

    return regress(12), regress(5), regress(7)


def choose(features, coef):
    x = features["x"]
    correction, raw, now = x @ coef[0]
    baseline = c.gap(features["values"])
    return {
        "main": int(baseline + correction > 0),
        "raw": int(raw > 0),
        "immediate": int(baseline + now > 0),
        "public": int(baseline + x[:5] @ coef[1][:, 0] > 0),
        "with_table": int(baseline + x[:7] @ coef[2][:, 0] > 0),
    }


def batch(seed, idx, weights, model, coef):
    params = c.j.h.fit(seed)
    return [
        c.compare(
            seed,
            k,
            c.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            params,
            weights,
            model,
            lambda v: choose(v, coef),
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = c.f.develop(seeds[0] + 30000, 4)
    before = c.f.snapshot(weights)
    model = c.b.reader(seeds[0] + 40000, weights)
    samples = develop(seeds[0] + 50000, weights, model)
    coef = fit(samples)
    reports = [batch(s, i, weights, model, coef) for i, s in enumerate(seeds)]
    assert before == c.f.snapshot(weights)
    return {
        "version": c.a.version(),
        "batches": reports,
        "fit": [len(samples), sum(r[2] for r in samples)],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
