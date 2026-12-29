"""Physical rule identification and terminal joint utility under six actual probes."""

import json

import numpy as np
import rtm_repair_memodaydory_copperfirthswift as y
import rtm_repair_memodaydory_pewterbrambling as judge
from rtm_repair_memodaydory_copperfirthswift import b, c, e, m, x

SEEDS = range(153801001, 153801005)


def requests(t, plan, idx, prior, p):
    obs = c.symbol(*t.read(5))
    coin = t.coins[5][:, 0]
    end = b.ending(plan, idx, obs, p)
    both, no, yes = end
    weights = prior.reshape(-1, 3, 3) / np.outer(b.ALPHA, b.ALPHA)
    ref = x.coords(both, weights)
    base = (
        np.column_stack([(prior * m.a.evidence(both)).max(1), b.utility(ref)])
        / ref[0][:, None]
    )
    scores = []
    for j in range(2):
        sums = np.zeros_like(base)
        check = np.zeros_like(prior)
        for reply in (no, yes):
            v = both.copy()
            v[:, j] = reply[:, j]
            mass = prior * m.a.evidence(v)
            check += mass
            sums[:, 0] += mass.max(1)
            sums[:, 1] += b.utility(x.coords(v, weights))
        np.testing.assert_allclose(
            check, prior * m.a.evidence(both), rtol=2e-13, atol=1e-11
        )
        scores.append(sums / ref[0][:, None] - base)
    gains = np.stack(scores, axis=1)
    assert gains.min() > -2e-13 and np.all(np.abs(gains[obs == 2]) < 2e-13)
    best = b.choose(gains[:, :, 1], coin)
    np.testing.assert_array_equal(x.select(end, prior, coin, True), best)
    return (
        {
            "memory": best,
            "identify": b.choose(gains[:, :, 0], coin),
            "variance": c.choose(plan.gain[5], idx, obs, coin, "best"),
            "random": coin.astype(np.intp),
        },
        gains,
        end,
        obs,
    )


def outcomes(t, plan, idx, policy, end):
    active = {
        key: e.moments(plan, idx * 7 + c.step(t, 5, q).digit)
        for key, q in policy.items()
    }
    pick = policy["memory"]
    ix = np.arange(len(pick)), pick
    value = t.read(5)[1][ix]
    for key, opp in [("passive", np.zeros_like(value)), ("coin", t.coins[5][:, 1])]:
        s = value ^ opp
        reply = t.do(5, s, pick)
        v = end[0].copy()
        negative = np.where((reply == value)[:, None], end[1][ix], end[2][ix])
        v[ix] = np.where(opp[:, None], negative, v[ix])
        active[key] = v
    assert t.calls == 11 * len(pick)
    return active


def integrate(log, obs, end, prior, case, policy, coin):
    prob, unasked, neg, pos = judge.oracle(log, obs, case)
    n = len(obs)

    def measure(v, truth):
        first, second = truth.T
        ref = (first, second, first * second)
        model = m.normalize(v, prior)
        score = judge.expectation(model, ref)
        raw = judge.enumerate_scores(
            [z[:32] for z in model], [z[:32] for z in ref], "joint"
        )
        np.testing.assert_allclose(score[:32], raw, atol=2e-13, rtol=0)
        return score

    baseline = measure(end[0], unasked)
    active = []
    for j in range(2):
        utility = np.zeros((n, 3))
        for chance, rate, v in [
            (1 - prob[:, j], neg, end[1]),
            (prob[:, j], pos, end[2]),
        ]:
            both = end[0].copy()
            both[:, j] = v[:, j]
            truth = unasked.copy()
            truth[:, j] = rate[:, j]
            utility += chance[:, None] * measure(both, truth)
        active.append(utility)
    full = np.stack(active, axis=1)
    scores = {k: full[np.arange(n), pick] for k, pick in policy.items()}
    scores["passive"] = baseline
    scores["coin"] = np.where(coin[:, None], scores["memory"], baseline)
    return judge.summarize(scores, scores["memory"])


def trial(seed, k, model, n=m.N):
    p, _, plan, R, _ = model.base
    tags, stream, hidden = y.scenario(seed, n, k)
    _, addr = m.history(stream, plan)
    prior, _ = y.recurrent(
        m.likelihood(plan, addr), tags, R.ravel(), model.weight, model.eps
    )
    t = next(stream)
    log, idx = b.prefix(t, plan)
    policy, gains, end, obs = requests(t, plan, idx, prior, p)
    values = outcomes(t, plan, idx, policy, end)
    predicted = {
        key: np.argmax(prior * m.a.evidence(v), axis=1) for key, v in values.items()
    }
    sig = b.observe_target(t)
    pred = {k: b.decode(m.normalize(v, prior), sig) for k, v in values.items()}
    pred["direct"] = m.direct_vote(m.normalize(values["memory"], prior), sig)
    # The evaluator may read laws and labels only after all decisions have been made.
    law = (np.sign(hidden - 0.5) + 1).astype(int)
    true = 3 * law[:, 0] + law[:, 1]
    labels = {k: (v == true) for k, v in predicted.items()}
    ids = {
        k: [
            int(z.sum()),
            int((labels["memory"] & ~z).sum()),
            int((~labels["memory"] & z).sum()),
        ]
        for k, z in labels.items()
    }
    case = b.Params(0.06, 0.82, hidden, 0.18) if k == 9 else b.Params(delta=hidden)
    conditional = integrate(log, obs, end, prior, case, policy, t.coins[5][:, 1])
    possible = gains.max(1) > 1.0e-14
    types = np.bincount(2 * possible[:, 0] + possible[:, 1], minlength=4)
    return {
        "scores": m.scores(t, pred),
        "conditional": conditional,
        "identification": ids,
        "types": types.tolist(),
        "requests": {
            k: int((pick != policy["memory"]).sum()) for k, pick in policy.items()
        },
    }


def study(seeds):
    return [y.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
