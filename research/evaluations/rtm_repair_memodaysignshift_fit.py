"""R9043. Learn a signed block structure from paired negative controls."""

import numpy as np
import rtm_repair_memodaysignshift_data as data
import rtm_repair_memodaysignshift_direct as direct


def evidence(d, a, y):
    if (
        d.ndim != 2
        or d.shape[1] != 8
        or a.shape != (len(d), 2)
        or a.shape != y.shape
        or not (a[:, 0] < a[:, 1]).all()
        or a.min() < 0
        or a.max() >= 8
        or not (np.isin(y, (0, 1)).all() and np.isin(d, (0, 1)).all())
    ):
        raise ValueError("Need two visible distinct probes per episode")
    both = np.take_along_axis(d, a, axis=1).all(-1)
    i, j = a[both].T
    prod = np.prod(2 * y[both].astype(np.int64) - 1, axis=-1)
    total = np.zeros((8, 8), np.int64)
    count = np.zeros_like(total)
    np.add.at(total, (i, j), prod)
    np.add.at(count, (i, j), 1)
    return total + total.T, count + count.T


def discover(g, prior):
    total, count = prior
    raw = np.einsum("ijk,jk->i", g, total)
    winner = int(raw.argmax())
    k = float(np.clip(raw[winner] / max(1, (np.abs(g[winner]) * count).sum()), 0, 0.90))
    return winner, k


def adapt(g, moves, winner, k, recent):
    # Only 17 supported hypotheses. Hypotheses are shared, observations are not.
    ids = np.r_[winner, moves[winner]]
    local = g[ids]
    total, count = recent
    aligned = np.einsum("ijk,jk->i", local, total)
    support = np.einsum("ijk,jk->i", np.abs(local), count)
    value = 0.25 * (
        (support + aligned) * np.log1p(k) + (support - aligned) * np.log1p(-k)
    )
    value[0] += np.log(16)
    p = np.exp(value - value.max())
    p /= p.sum()
    return (p[:, None, None] * local).sum(0), p


def strength(rates):
    a, b = rates
    return (0.8 * (a - b) / (a + b - 2 * a * b)) ** 2


def evaluate(g, moves, history, recent, winner, k, r):
    adapted, posterior = adapt(g, moves, winner, k, recent)
    fresh = direct.fit(g, recent, k)
    old_k = strength(data.RATES[0])
    current = strength(data.RATES[r])
    fixed, fused = direct.posterior(g, moves, history, recent, old_k, current)
    old = direct.fit(g, history, old_k)
    prior = 0.5 * fixed + 0.25 * old + 0.25 / len(g)
    mixed = prior * direct.fit(g, recent, current)
    mixed /= mixed.sum()
    summaries = np.stack((fresh, fused, mixed)) @ g.reshape(len(g), -1)
    return np.stack(
        [adapted, g[winner], np.eye(8), *summaries.reshape(3, 8, 8)]
    ), posterior


def fit(obs):
    g = direct.graphs()
    moves = direct.transition(g)
    winners = []
    strength = []
    out = np.empty((4, 24, 6, 8, 8))
    posterior = np.empty((4, 24, 17))
    changed = np.empty((4, 24))
    for j in range(24):
        history = evidence(*(obs[key][j] for key in ("d", "a", "y")))
        winner, k = discover(g, history)
        winners.append(winner)
        strength.append(k)
        for r in range(4):
            d, a, y = (obs["new_" + key][r, j] for key in ("d", "a", "y"))
            ev = evidence(d, a, y)
            out[r, j], posterior[r, j] = evaluate(g, moves, history, ev, winner, k, r)
            altered = y.copy()
            altered[0, 0] ^= 1
            alt, _ = adapt(g, moves, winner, k, evidence(d, a, altered))
            changed[r, j] = np.max(np.abs(alt - out[r, j, 0]))
            altered[0, 0] ^= 1
            restored, _ = adapt(g, moves, winner, k, evidence(d, a, altered))
            np.testing.assert_array_equal(restored, out[r, j, 0])
    return {
        "winner": np.asarray(winners),
        "k": np.asarray(strength),
        "matrix": out,
        "posterior": posterior,
        "changed": changed,
    }


def report():
    return {
        "run": 9043,
        "registration": data.REG,
        "sources": [data.PINS[9042]],
        "arms": data.ARMS,
        "layout": "Old graph chosen by signed count, recent evidence averaged over the original and 16 polarity shifts. Full controls marginalize over 2240 old graphs.",
    }, fit({k: v for k, v in data.read(9042).items() if not k.startswith("test_")})


if __name__ == "__main__":
    data.io.save(data.file(9043, "fit"), *report())
