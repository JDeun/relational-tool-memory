"""Learn a hazard by prequential observation likelihood on disjoint services."""

import json

import numpy as np
import rtm_repair_memodaydory_clearfenlark as q

SEEDS = range(280701001, 280701009)
RATES = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5)


def timetable(seed, idx, k):
    rng = q.a.stream(seed, 106, k)
    left, right = int(rng.integers(7, 12)), int(rng.integers(15, 20))
    first = q.schedule(idx, k)
    return [first ^ int(left <= z < right) for z in range(24)], (left, right)


def loss(likelihood, rate):
    p = 0.5
    nll = 0.0
    for left, right in likelihood:
        norm = (1 - p) * left + p * right
        assert 0 < norm <= 1 + 1e-10
        nll -= np.log(norm)
        p = q.prior_after(rate, p * right / norm)
    return nll


def calibration(first, n=8):
    scores = np.zeros(len(RATES))
    for idx, seed in enumerate(range(first, first + n)):
        params = q.j.h.fit(seed)
        for k in range(8):
            truth, _ = timetable(seed, idx, k)
            events = q.release(
                seed, k, q.u.KINDS[(idx + k) % 4], (idx + k) % 8 >= 4, truth
            )
            records = q.live(events, params, k, 0.5)
            likelihood = [v[6] for v in records]
            scores += [loss(likelihood, rate) for rate in RATES]
            assert all(not v[0][1].done for v in records)
    return RATES[int(scores.argmin())], scores / (n * 8 * 24)


def batch(seed, idx, weights, model, bank, rate):
    params = q.j.h.fit(seed)
    rules = {
        "memory": rate,
        "static": 0.0,
        "balanced": 0.5,
        "independent": "independent",
        "dependent": "dependent",
    }
    return [
        q.compare(
            seed,
            k,
            q.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            params,
            weights,
            model,
            bank,
            rules,
            *timetable(seed, idx, k),
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = q.f.develop(seeds[0] + 30000, 4)
    before = q.f.snapshot(weights)
    model = q.b.reader(seeds[0] + 40000, weights)
    rate, scores = calibration(seeds[0] + 50000)
    bank = q.lut.catalog(weights)
    reports = [batch(s, i, weights, model, bank, rate) for i, s in enumerate(seeds)]
    assert before == q.f.snapshot(weights)
    return {
        "version": q.a.version(),
        "batches": reports,
        "fit": [rate, *scores.tolist()],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
