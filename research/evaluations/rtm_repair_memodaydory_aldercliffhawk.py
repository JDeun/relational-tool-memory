"""Mix two transfer operators inside disagreeing request pairs, before final selection."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_sunwardwillow as ledger
from rtm_repair_memodaydory_amberstreamfinch import agent, core, gate, u

SEEDS = range(219301001, 219301005)
EXTRA = ("aligned", "pairmix", "pairout", "pairdirect", "half")
e = core.gate.model.e


def strength(p, pub):
    z = p.copy()
    r = np.arange(len(z))
    z[r, pub] = -np.inf
    return 0.01 + abs(p[r, pub] - z.max(1)).reshape(-1, 2).sum(1)


def combine(v, facts, left, right, f, a, index, alpha):
    z = np.zeros((len(alpha), left.shape[-1]))
    for side in (0, 1):
        for j in range(5):
            row = v.labels[index, j]
            r = row + side * left.shape[1]
            q = (1.0 - ((1.0 - alpha) * f[r] + alpha * a[r])) * 0.5
            z += facts[side, index, j, None] * (
                (1.0 - q[:, None]) * left[side, row] + q[:, None] * right[side, row]
            )
    z[np.arange(len(z)), core.gate.g.public(v)[index]] += 1.0 - v.u[index]
    return z


def trial(seed, k, t, r, n=256):
    box = {}
    original = core.gate.observe

    def interpret(key, state, R, F, M, obs, dense=False):
        aligned, pick, w = agent.transfer(
            R, F, M, obs, state["old"], dense, stay=key == "static"
        )
        if key != "active":
            return aligned, pick, w
        f, choice = gate.decode(R, F, M, obs, state["old"], dense, "four")
        if not dense:
            box.update(f=f, a=aligned)
        return f, choice, w

    def extend(state, alt, info):
        alt["aligned"] = box["a"]

    def watch(x, kind, req, v, op, wt, views, *args, **kwargs):
        out = original(x, kind, req, v, op, wt, views, *args, **kwargs)
        if "f" not in box:
            return out
        f, a = box["f"], box["a"]
        pub = core.gate.g.public(v)
        box["public"] = pub
        before = e.constrained(v, op, views[0][0][2], views[0][0][3], wt, False)[0]
        v = v._replace(u=out[0])
        facts = e.factors(v, op, wt)
        carry = (before == pub) | (
            e.constrained(v, op, views[0][0][2], views[0][0][3], wt, False)[0] == pub
        )
        states = []
        for j, version in enumerate(views):
            L, H, S, refs = version[0]
            lock = e.constrained(v, op, S, refs, wt, False)[1]
            if j in (1, 3, 5):
                lock = lock | carry

            def decide(m, mask=lock):
                return e.legacy.guard(m, np.where(mask, pub, -1), pub)[0]

            p, q = [
                e.expand(v, facts, table, np.ones(len(pub), bool))
                for table in (S, u.p.route(L, H, a))
            ]
            first, second = decide(p), decide(q)
            changed = req & np.repeat((first != second).reshape(-1, 2).any(1), 2)
            protect = lock | ((first == pub) & (second == pub))
            z0, z1 = strength(p, pub), strength(q, pub)
            alpha = np.repeat(z1 / (z0 + z1), 2) * changed
            weight = alpha[:, None]
            direct = p + weight * (q - p)
            mass = p.copy()
            index = np.flatnonzero(changed)
            mass[index] = combine(v, facts, L, H, f, a, index, alpha[index])
            np.testing.assert_allclose(mass, direct, rtol=0, atol=2.0e-12)
            ans = decide(mass, protect)
            check = decide(direct, protect)
            np.testing.assert_array_equal(ans, check)
            np.testing.assert_array_equal(ans[~changed], first[~changed])
            assert np.all(ans[protect] == pub[protect])
            late = np.where(alpha > 0.5, second, first)
            half = decide(np.where(changed[:, None], (p + q) * 0.5, p), protect)
            states.append(
                (first, second, ans, late, check, half, alpha, protect, changed)
            )
        for i, j in ((0, 2), (0, 4), (3, 5)):
            for a0, b0 in zip(states[i], states[j], strict=True):
                np.testing.assert_array_equal(a0, b0)
        box["result"] = states[3]
        return out

    def after(target, groups, pred, kw, record, state):
        record["compare"].extend(EXTRA)
        req = record["req"]
        f, a, mix, late, check, half, w, protect, disagree = box["result"]
        np.testing.assert_array_equal(pred["protected"][req], f[req])
        np.testing.assert_array_equal(pred["aligned"][req], a[req])
        for key, val in zip(EXTRA[1:], (mix, late, check, half), strict=True):
            pred[key] = np.where(req, val, pred["protected"])

        def pairs(q):
            return q.reshape(-1, 2).any(1)

        def count(q):
            return int(q.sum())

        info = kw["info"]
        info["offer"] = [
            count(disagree) // 2,
            count(w > 0.5) // 2,
            count(pairs((mix != f) & req)),
            count(pairs((mix != a) & req)),
            count(pairs((mix != late) & req)),
            count((mix != a) & (mix != f) & req),
            count(protect & disagree),
            round(w.sum() * 5.0e5),
        ]
        info["transitions"] = ledger.changes(target, groups, pred, box["public"])
        stats = []
        valid = req & record["held"] & groups.astype(bool)
        for key in (
            "protected",
            "aligned",
            "alignfree",
            "pairout",
            "half",
            "pairdirect",
        ):
            good = pred["pairmix"] == target
            baseline = pred[key] == target
            m, n0 = [q.reshape(-1, 2).all(1) for q in (good, baseline)]
            stats.extend([count(m & ~n0), count(~m & n0)])
            for mask in (~groups.astype(bool), groups.astype(bool), valid):
                stats.extend(
                    [count(good & ~baseline & mask), count(~good & baseline & mask)]
                )
        info["contrast"] = stats

    with patch.object(core.gate, "observe", watch):
        return agent.compare(
            seed,
            k,
            t,
            r,
            n,
            controls=("alignfree",),
            interpret=interpret,
            extend=extend,
            after=after,
        )


def study(seeds):
    return [core.batch(s, trial) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
