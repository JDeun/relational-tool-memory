"""Learn when to condition retained phase probabilities on direction or on lag."""

import json

import numpy as np
import rtm_repair_memodaydory_elmcrestjay as u
from rtm_repair_memodaydory_elmcrestjay import a, f, g, m, r, v, z

SEEDS = range(256301001, 256301005)
ARMS = (
    "memory",
    "direct",
    "analytic",
    "single",
    "repeat",
    "lag",
    "pair",
    "late",
    "opposite",
    "now",
)


def compact(state):
    tail = state[[0, 2]]
    return state.sum(0), tail.sum(1), tail.sum((2, 3))


def pieces(state, alpha):
    joint, om, lag = state
    by_pair = om / joint.sum(0)
    by_lag = lag / joint.sum((1, 2))
    return joint * (alpha * by_pair[:, None] + (1 - alpha) * by_lag[:, :, None, None])


def step(state, ev, signs, theta):
    joint = state[0]
    prior, repeat = pieces(state, theta[int(len(signs) > 18)])
    before = prior * ev
    recurrent = repeat * ev
    obs = joint * ev
    transfer = before * u.hazard(len(signs))
    arrived = transfer[:, ::-1]
    churn = 0.4 * (recurrent[:, ::-1] - recurrent)
    flip = u.rates(signs)

    def move(x):
        return ((1 - flip) * x + flip * x[:, :, ::-1]) / obs.sum()

    total = move(obs - transfer + arrived + churn)
    compartments = np.stack(
        (move(before - transfer), move(recurrent + churn + 0.5 * arrived))
    )
    return total, compartments.sum(1), compartments.sum((2, 3))


def expand(state, ev, signs, theta):
    unswitched, repeat = pieces(state, theta[int(len(signs) > 18)])
    full = np.stack((unswitched, state[0] - unswitched - repeat, repeat))
    assert full.min() >= -1e-12
    return compact(u.step(full, ev, signs))


def mode(state):
    return state[0].sum((0, 1))


def fit(samples):
    numer = np.zeros(2)
    denom = np.zeros(2)
    for stream in samples:
        full = u.start()
        signs = []
        for n, row in enumerate(stream):
            current = compact(full)
            signs.append(row[6])
            ev = row[3].sum(1)
            full = u.step(full, ev, signs)
            if n < 6 or n >= 23:
                continue
            bucket = int(n >= 18)
            baseline = step(current, ev, signs, (0.0, 0.0))[0]
            diff = step(current, ev, signs, (1.0, 1.0))[0] - baseline
            numer[bucket] += np.sum((full.sum(0) - baseline) * diff)
            denom[bucket] += np.sum(diff * diff)
    assert (denom > 0).all()
    return np.clip(numer / denom, 0.0, 1.0)


def training(seed, counts):
    return [u.sample(seed, j, k, counts) for j in range(4) for k in range(8)]


def stamp(state):
    return np.concatenate([part.ravel() for part in state])


def read(stream, theta, external=False, broken=False):
    state = compact(u.start())
    signs = []
    rows = []
    advance = expand if external else step
    for n, row in enumerate(stream):
        mat, pool, bit = row[3], row[5], row[6]
        p = mode(state)
        j = g.pick(mat, p, pool)
        signs.append(bit ^ int(broken and n in (3, 9, 15)))
        state = advance(state, mat.sum(1), signs, theta)
        phase = state[2].sum(1)
        rows.append((j, p, stamp(state), float(phase[1] + 0.5 * phase[0])))
    return rows


def exact(stream):
    state = u.start()
    signs = []
    rows = []
    for row in stream:
        mat, pool, bit = row[3], row[5], row[6]
        p = u.mode(state)
        _, (single, repeat) = u.types(state)
        signs.append(bit)
        state = u.step(state, mat.sum(1), signs)
        rows.append(
            (
                g.pick(mat, p, pool),
                g.pick(mat, single, pool),
                g.pick(mat, repeat, pool),
                u.types(state)[0][1],
            )
        )
    return rows


def audit(stream, theta, base):
    ref = read(stream, theta, True)
    for a0, b0 in zip(base, ref, strict=True):
        assert a0[0] == b0[0]
        np.testing.assert_allclose(a0[2], b0[2], rtol=0, atol=1e-12)
        np.testing.assert_allclose(a0[1], b0[1], rtol=0, atol=1e-12)
    fault = None
    for change in (True, False, True, False):
        trial = read(stream, theta, broken=change)
        if change and fault is None:
            fault = trial
        for x, y in zip(trial, fault if change else base, strict=True):
            assert x[0] == y[0] and x[2].tobytes() == y[2].tobytes() and x[3] == y[3]
    return ref, fault


def late(mat, pool, p):
    raw = mat.ravel() @ pool
    diff = (mat * np.array([[1], [-1]])).ravel() @ pool
    sign = np.divide(diff, raw, out=np.zeros_like(raw), where=raw > 0)
    weights = raw * np.exp(sign * np.arctanh(p[0] - p[1]))
    return f.rank(weights / weights.sum())


def validate(seed, k, counts, theta):
    stream = u.sample(seed, 4, k, counts)
    base = read(stream, theta)
    ref, fault = audit(stream, theta, base)
    truth = exact(stream)
    ends = [read(stream, (i, i)) if not np.all(theta == i) else base for i in (0, 1)]
    pending = []
    for n, (_, s, i, mat, out, pool, _, _) in enumerate(stream):
        j, p, _, prob = base[n]
        analytic, single, repeat, pr = truth[n]
        ids = {
            "memory": j,
            "direct": ref[n][0],
            "analytic": analytic,
            "single": single,
            "repeat": repeat,
            "lag": ends[0][n][0],
            "pair": ends[1][n][0],
            "late": late(mat, pool, p),
            "opposite": g.pick(mat, p[::-1], pool),
            "now": f.rank(mat.ravel() @ pool),
        }
        test = n in (6, 12, 18)
        diag = {
            "revision": int(test),
            "restored": int(test and fault[n][0] != j),
            "uncertain": int(abs(prob - 0.5) <= 0.1),
            "close": int(abs(prob - pr) < 0.01),
        }
        pending.append(
            (s, {key: out[h] for key, h in ids.items()}, {key: i for key in ids}, diag)
        )
    metrics = u.grade_type(base[-1][3], int(k >= 4))
    metrics.update(
        full=round((truth[-1][3] - int(k >= 4)) ** 2 * 1e9),
        earlycoef=round(theta[0] * 1e6),
        latecoef=round(theta[1] * 1e6),
    )
    for n, row in enumerate(pending):
        row[-1].update(metrics if n == 23 else dict.fromkeys(metrics, 0))
    return v.finish(pending, ARMS, r.split(seed, 4, k))


def batch(seed):
    counts = m.train(seed, z.Clock)
    theta = fit(training(seed, counts))
    return [validate(seed, k, counts, theta) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
