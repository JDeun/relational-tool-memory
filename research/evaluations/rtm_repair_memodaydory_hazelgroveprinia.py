"""Infer intervention contrast and switching rate from another unlabeled cohort."""

import json

import numpy as np
import rtm_repair_memodaydory_sedgebrooklark as v
from rtm_repair_memodaydory_sedgebrooklark import a, b, m, t

SEEDS = range(164701001, 164701005)
GAMMA = (0.1, 0.2, 0.3, 0.4, 0.45)


def law(k):
    return v.MODELS if k < 4 else (v.MODELS[0], (1.0, 0.3, 3 / 7))


def calibration(seed, k):
    rng = np.random.default_rng(seed + 12000)
    h = m.H[k] if k != 7 else 0.05
    log, _ = t.history(rng, 64, h, law(k))
    return log.ask(True)


def relative(q, h, g):
    ratios = m.odds(q, g=g)
    p = np.full(q.shape[1], 0.5)
    ll = 0.0
    for r in ratios:
        z = (1 - p) + r * p
        ll += np.log(z).sum()
        p = h + (1 - 2 * h) * r * p / z
    return float(ll)


def fit(q):
    z = [(relative(q, h, g), h, g) for h in v.GRID for g in GAMMA]
    return max(z)[1:]


def moment(q):
    # +1 on the injected name, -1 on the old name.
    x = (q == 2).astype(float) - (q == 1) + 0.5
    g = float(np.clip(x.mean(), 0.01, 0.5))
    cov = ((x[1:] - g) * (x[:-1] - g)).mean()
    return float(np.clip(0.5 * (1 - cov / g**2), 0.0, 0.5)), g


def trial(seed, k, model, tab, n=2048):
    cal = calibration(seed, k)
    h, g = fit(cal)
    mh, mg = moment(cal)
    rng = np.random.default_rng(seed)
    log, state = t.history(rng, n, m.H[k], law(k), flip=k == 7)
    response = log.ask(True)
    r = m.odds(response, g=g)
    fixed = v.ratio(response)
    rate = m.filter_state(r, h)
    ref = m.direct(r, h)
    exact = m.filter_state(m.odds(response, g=law(k)[1][1]), m.H[k])
    rates = {
        "memory": rate,
        "expanded": ref,
        "moment": m.filter_state(m.odds(response, g=mg), mh),
        "bank": v.bank(fixed),
        "single": m.filter_state(fixed),
        "last": m.filter_state(r[-1:], 0.0),
        "four": m.filter_state(r[-4:], 0.0),
        "known": 1 - exact if k == 7 else exact,
    }
    z = v.evaluate(rng, n, model, tab, state, rates, float(abs(rate - ref).max()))
    assert sum(z["scores"]["expanded"][1]) == sum(z["scores"]["expanded"][2]) == 0
    z["params"] = [h, g, mh, mg]
    return z


def batch(seed):
    model = b.fit(seed)
    tab = t.tables(model, (8,))[8]
    return [0, [trial(seed + 100 * k, k, model, tab) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
