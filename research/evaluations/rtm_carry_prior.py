"""R1107. Estimate the incidence of two causes from observed checks alone."""

import json

import numpy as np
import rtm_carry_state as state

GROUPS = {
    "frequency": [0] + [1] * 8,
    "cause": [0] + [1, 2] * 4,
    "timing": [0] + [j for j in range(1, 5) for _ in range(2)],
    "joint": list(range(9)),
}


def components():
    mass = state.factors.age.baseline(64)[0][:63]
    schedule = np.zeros((9, 63, 2))
    for i, v in enumerate(mass):
        j = 1 + (i // 16) * 2
        schedule[j, i, 0] = schedule[j + 1, i, 1] = v / 2
    prior = schedule.sum((1, 2))
    prior[0] = 1 - prior.sum()
    return prior, schedule / prior[:, None, None]


def hazards(mix):
    assert mix.ndim == 2 and mix.shape[1] == 9 and mix.min() >= 0
    np.testing.assert_allclose(mix.sum(1), 1, rtol=0, atol=1e-12)
    by_time = np.einsum("ij,jtc->itc", mix, components()[1])
    alive = mix[:, :1] + by_time.sum(-1)[:, ::-1].cumsum(-1)[:, ::-1]
    return np.divide(
        by_time,
        alive[..., None],
        out=np.zeros_like(by_time),
        where=alive[..., None] > 0,
    )


def run(row, mix):
    z = np.empty((len(mix), 64))
    p = state.kernel(
        row, np.zeros((len(mix), 64, 3)), onset=hazards(mix), likelihood_out=z
    )[2]
    return p, np.log(z).cumsum(-1)


def check(row):
    prior, _ = components()
    p, log = run(row, np.eye(9))
    z = np.empty((1, 64))
    expected = state.kernel(row, np.zeros((1, 64, 3)), likelihood_out=z)[2][0]
    w = np.exp(log - log.max(0)) * prior[:, None]
    w /= w.sum(0)
    law = (w[..., None, None] * p).sum(0)
    direct, ell = run(row, prior[None])
    error = max(
        abs(law - expected).max(),
        abs(direct[0] - expected).max(),
        abs(ell - np.log(z).cumsum(-1)).max(),
    )
    assert error < 1e-10
    return log[:, -1], float(error)


def estimate(log, groups):
    prior, _ = components()
    index = np.array(groups)
    base = np.bincount(index, weights=prior)
    cond = (np.arange(len(base))[:, None] == index) * prior / base[:, None]
    like = np.exp(log - log.max(1, keepdims=True)) @ cond.T
    weights = base
    history = []
    for i in range(65):
        mass = like @ weights
        objective = np.log(mass).sum() + 32 * (base * np.log(weights)).sum()
        history.append(float(objective))
        if i < 64:
            counts = (like * weights / mass[:, None]).sum(0)
            weights = (counts + 32 * base) / (len(like) + 32)
    assert np.min(np.diff(history)) >= -1e-10
    return weights @ cond, history


def records(folder, start, stop):
    meta = json.loads(state.PATH.read_bytes())
    assert meta["inputs"] == state.aligned.INPUT
    for v in state.factors.history.versions[start:stop]:
        rows = state.factors.load(folder, v)
        assert state.factors.digest(rows) == meta["versions"][str(v)]["factors"]
        yield from zip(*rows, strict=True)


def learn(folder):
    assert list(state.factors.history.versions[:4]) == [803, 806, 820, 825]
    values, errors = zip(*(check(row) for row in records(folder, 0, 4)), strict=True)
    log = np.stack(values)
    assert log.shape == (128, 9)
    mix = {"legacy": components()[0].tolist()}
    history = {}
    for name, groups in GROUPS.items():
        weights, history[name] = estimate(log, groups)
        mix[name] = weights.tolist()
    return {
        "run": 1107,
        "training": 128,
        "logEvidence": log.tolist(),
        "maxError": max(errors),
        "mixtures": mix,
        "penalizedRelativeLogLikelihood": history,
    }
