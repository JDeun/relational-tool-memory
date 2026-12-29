"""One learned relation matrix changes the next intervention on both axes."""

import json

import numpy as np
from rtm_repair_memodaydory_copperfirthswift import (
    b,
    c,
    e,
    fit,
    m,
    recurrent,
    scenario,
    x,
)

SEEDS = range(154401001, 154401005)


def features(total, part):
    l, f = total[..., :3], total[..., 3:]
    u, v = part[..., :3], part[..., 3:]
    return np.stack((l, 7 * l - 15 * f, u, 7 * u - 15 * v), axis=-2)


def relation(end, prior, thin=False):
    total, part, _ = end
    row = features(total, part)
    w = prior.reshape(-1, 3, 3) / np.outer(x.ALPHA, x.ALPHA)
    left = row[:, 0] @ w
    right = row[:, 1].swapaxes(-1, -2)
    if thin:
        first = left[:, :2] @ right
        return first[:, :, :2], left[:, 2:] @ right[:, :, :2], first[:, :, 2:]
    mat = left @ right
    return mat[:, :2, :2], mat[:, 2:, :2], mat[:, :2, 2:]


def extra(a):
    return b.a.surplus(a[:, 1, 0], a[:, 0, 1], a[:, 1, 1])


def gains(end, prior, obs, thin=False):
    base, one, two = relation(end, prior, thin)
    f = extra(base)
    q = np.column_stack(
        [extra(part) + extra(base - part) - f for part in (one, two)]
    ) / (192**2 * base[:, 0, 0, None])
    q[obs == 2] = 0.0
    return q


def expanded(end, prior, literal=True):
    w = prior.reshape(-1, 3, 3) / np.outer(x.ALPHA, x.ALPHA)
    whole = x.coords(end[0], w)
    v = b.utility(whole, literal)
    out = []
    for j in (0, 1):
        acc = np.zeros(len(v))
        for part in end[1:]:
            z = end[0].copy()
            z[:, j] = part[:, j]
            acc += b.utility(x.coords(z, w), literal)
        out.append((acc - v) / whole[0])
    return np.column_stack(out)


def select(end, prior, obs, coin, thin=False):
    score = gains(end, prior, obs, thin)
    mask = np.abs(np.abs(score[:, 1] - score[:, 0]) - 1e-14) <= 2e-15
    choice = b.choose(score, coin)
    if mask.any():
        choice[mask] = x.select(tuple(v[mask] for v in end), prior[mask], coin[mask])
    return choice, score, mask


def trial(seed, k, model, n=2048):
    p, _, plan, r, _ = model.base
    tags, stream, _ = scenario(seed, n, k)
    _, addr = m.history(stream, plan)
    prior, _ = recurrent(
        m.likelihood(plan, addr), tags, r.ravel(), model.weight, model.eps
    )
    t = next(stream)
    _, idx = b.prefix(t, plan)
    obs = c.symbol(*t.read(5))
    coin = t.coins[5][:, 0]
    end = b.ending(plan, idx, obs, p)
    pick, score, mask = select(end, prior, obs, coin)
    small, other, guard = select(end, prior, obs, coin, True)
    full = expanded(end, prior)
    assert score.min() >= -2e-12
    err = max(
        float(np.max(abs(row - full)))
        for row in (other, score, expanded(end, prior, False))
    )
    assert err <= 2e-12
    literal = x.select(end, prior, coin, True)
    for alt in (small, literal, x.select(end, prior, coin)):
        np.testing.assert_array_equal(pick, alt)
    # Same intervention with the same noise. Replay for comparison only.
    row = c.step(t, 5, pick)
    check = c.step(t, 5, literal)
    assert t.calls == 7 * n
    np.testing.assert_array_equal(row.reply, check.reply)
    np.testing.assert_array_equal(row.digit, check.digit)
    sig = b.observe_target(t)

    def forecast(item):
        return m.normalize(e.moments(plan, idx * 7 + item.digit), prior)

    pred = b.decode(forecast(row), sig)[0]
    ref = m.direct_vote(forecast(check), sig)[0]
    np.testing.assert_array_equal(pred, ref)
    return {
        "hits": b.hits(pred == t.truth[-1]),
        "error": err,
        "near": int(mask.sum()),
        "thin": int(guard.sum()),
        "ties": int((abs(score[:, 1] - score[:, 0]) <= 1.0e-14).sum()),
        "positive": int((score.max(1) > 1.0e-14).sum()),
    }


def study(seeds):
    out = []
    for s in seeds:
        model, _, _ = fit(s, False)
        out.append([trial(s + 100 * i, k, model) for i, k in enumerate(m.CASES)])
    return out


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
