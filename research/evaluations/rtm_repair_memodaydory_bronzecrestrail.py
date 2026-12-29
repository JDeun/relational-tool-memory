"""Integrate a locked two-decision policy under the actual hidden dynamics."""

import json

import numpy as np
import rtm_repair_memodaydory_pewterbrambling as judge
from rtm_repair_memodaydory_paleridgewren import b, c, m, v, y

SEEDS = range(155201001, 155201005)
# (fifth reply follows S, two sixth symbols)
REPLY, LEFT, RIGHT = np.indices((2, 3, 3)).reshape(3, -1)
SIGNAL = np.stack((LEFT, RIGHT), axis=1)


def take(rows, pick):
    return rows[np.arange(len(pick)), pick]


def lock(t, model, bank, idx, obs, prior):
    p, _, plan, _, _ = model.base
    n = len(obs)
    q, path = v.compact(bank, idx, obs, prior)
    a, f = v.values(q)
    front = b.choose(a, t.coins[4][:, 0])
    pre = b.choose(f.max(-1), t.coins[4][:, 0])
    last = b.choose(take(f, pre), t.coins[5][:, 0])
    var = c.choose(plan.gain[4], idx, obs, t.coins[4][:, 0], "best")
    # Each first action has 18 possible public continuations.
    coin = np.repeat(t.coins[5][:, 0], 18)
    books = []
    worst = 0.0
    for i in range(2):
        signal = np.broadcast_to(SIGNAL, (n, 18, 2)).reshape(-1, 2)
        addr = (idx * 7 + obs)[:, None].repeat(18, 1)
        addr[..., i] += np.where(obs[:, i, None] == 2, 0, 3 + 2 * REPLY)
        addr = addr.reshape(-1, 2)
        end = b.ending(plan, addr, signal, p)
        w = prior.repeat(18, 0)
        optimal = v.joint.select(end, w, signal, coin)[0].reshape(n, 18)
        planned = (q[:, i] / path[:, i, :, None]).reshape(-1, 2)
        np.testing.assert_array_equal(b.choose(planned, coin), optimal.ravel())
        simple = c.choose(plan.gain[5], addr, signal, coin, "best").reshape(n, 18)
        mixtures = {}
        for j in range(2):
            for h in range(2):
                z = end[0].copy()
                z[:, j] = end[h + 1][:, j]
                mixtures[j, h] = m.normalize(z, w)
        # Weighted path values under model parameters must match the planning table.
        for j in range(2):
            total = 0.0
            for h in range(2):
                z = end[0].copy()
                z[:, j] = end[h + 1][:, j]
                total += b.utility(
                    v.joint.x.coords(
                        z, w.reshape(-1, 3, 3) / np.outer(b.ALPHA, b.ALPHA)
                    ),
                    True,
                )
            base = v.joint.x.coords(
                end[0], w.reshape(-1, 3, 3) / np.outer(b.ALPHA, b.ALPHA)
            )[0]
            worst = max(worst, float(np.max(abs(total / base - planned[:, j]))))
        books.append((optimal, simple, mixtures))
    return front, pre, last, var, books, worst


def evaluator(log, obs, p, policy):
    front, pre, last, var, books, worst = policy
    n = len(front)
    w = judge.truth_filter(log, p)
    ix = np.arange(n)

    def rate(h):
        return p.low + (p.high - p.low) * h

    def eff(o):
        return np.array([104.0, 88.0, 0.0])[o], np.array([59.0, 43.0, 45.0])[o]

    def ask(l, r, a, reply):
        use = np.arange(2) == a
        high = np.where(reply, 1 - p.error, p.error)
        return l * np.where(use, high, 1.0), r * np.where(use, 1 - high, 1.0)

    def mass(h, l, r):
        return rate(h) * l + (1 - rate(h)) * r

    l, r = eff(obs)
    den = mass(w, l, r).prod(1)
    out = {k: [] for k in ("optimal", "simple", "fixed", "read", "best")}
    for i, (opt, simple, mix) in enumerate(books):
        # Fifth response is conditioned on the observed symbols.
        a, z = ask(l[:, None], r[:, None], i, REPLY[None, :, None])
        w6 = judge.update(w[:, None], a, z, p._replace(delta=p.delta[:, None]))
        probability = mass(w[:, None], a, z).prod(-1) / den[:, None]
        signal, other = eff(SIGNAL)
        mult = np.prod(np.where(SIGNAL == 2, 2.0, 1.0), axis=-1) / 192**2
        choices = []
        true = []
        total = []
        for j in range(2):
            score = 0.0
            full = 0.0
            prob = 0.0
            for h in range(2):
                a, z = ask(signal, other, j, h)
                weight = probability * mass(w6, a, z).prod(-1) * mult
                w7 = judge.update(w6, a, z, p._replace(delta=p.delta[:, None]))
                x, y = rate(w7).reshape(-1, 2).T
                law = (x, y, x * y)
                pred = mix[j, h]
                raw = judge.expectation(pred, law)
                literal = judge.enumerate_scores(
                    [a[:32] for a in pred], [a[:32] for a in law], "joint"
                )
                worst = max(worst, float(np.max(abs(raw[:32] - literal))))
                score += weight[..., None] * raw.reshape(n, 18, 3)
                exact = judge.expectation(law, law)
                full += weight[..., None] * exact.reshape(n, 18, 3)
                prob += weight
            choices.append(score)
            true.append(full)
            total.append(prob)
        worst = max(
            worst,
            float(np.max(abs(total[0] - total[1]))),
            float(np.max(abs(total[0].sum(1) - 1))),
        )

        def pick(values, sel):
            return np.where(sel[..., None], values[1], values[0]).sum(1)

        out["optimal"].append(pick(choices, opt))
        out["simple"].append(pick(choices, simple))
        out["fixed"].append(pick(choices, last[:, None]))
        out["read"].append(pick(true, opt))
        out["best"].append(pick(true, true[1][..., 2] > true[0][..., 2]))

    def combo(key, decision):
        return np.stack(out[key], axis=1)[ix, decision]

    perfect = combo("best", np.argmax(np.stack(out["best"], 1)[:, :, 2], 1))
    results = {
        "memory": combo("optimal", front),
        "fixed": combo("fixed", pre),
        "late": combo("optimal", pre),
        "short": combo("optimal", var),
        "endvar": combo("simple", front),
        "variance": combo("simple", var),
        "read": combo("read", front),
        "best": perfect,
    }
    assert worst < 2e-12
    assert np.all(results["read"][:, 2] >= results["memory"][:, 2] - 2e-12)
    for score in results.values():
        assert np.all(perfect[:, 2] >= score[:, 2] - 2e-12)
    return {"error": worst, "conditional": judge.summarize(results, results["memory"])}


def trial(seed, k, model, bank, n=1024):
    t, log, idx, obs, prior, hidden, _ = v.enter(model, seed, k, n)
    policy = lock(t, model, bank, idx, obs, prior)
    assert t.calls == 4 * n
    p = b.Params(0.06, 0.82, hidden, 0.18) if k == 9 else b.Params(delta=hidden)
    return evaluator(log, obs, p, policy)


def study(seeds):
    out = []
    for s in seeds:
        model, _, _ = y.fit(s, False)
        bank = v.build(model)
        out.append([trial(s + 100 * i, k, model, bank) for i, k in enumerate(m.CASES)])
    return out


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
