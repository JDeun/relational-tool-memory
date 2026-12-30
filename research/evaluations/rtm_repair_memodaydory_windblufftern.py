"""Cross selection and refitting times with independent downstream verification."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_copperridgeauk as sampler
import rtm_repair_memodaydory_sunwardwillow as ledger
from rtm_repair_memodaydory_amberstreamfinch import agent, core, gate, u

SEEDS = range(221301001, 221301005)
EXTRA = ("aligned", "latepick", "bothfirst", "latefirst", "pairout", "half")


def design(R, F, M, obs, old, dense=False):
    f, choice = gate.decode(R, F, M, obs, old, dense, "four")
    a, _, wt = agent.transfer(R, F, M, obs, old, dense)
    x, r, y = obs
    d = u.p.context(R)[1]
    counts = np.bincount(r, minlength=len(d))
    h = gate.Features(R, M, obs, dense)
    coeff, _, _ = agent.posterior(h, old, dense)
    p = agent.select(x, M[r], coeff)[0] * d[r]
    q = gate.apply(x, M[r], choice) * d[r]
    loss = (y - q) ** 2 - (y - p) ** 2
    local = np.bincount(r, weights=loss, minlength=len(d)) / (counts + 4.0)
    globalvar = np.full_like(f, loss.mean())
    spread = np.abs(a - f)
    ones = np.ones_like(f)
    confidence = np.full_like(a, wt[:48].sum())
    X = np.column_stack(
        [
            ones,
            d,
            np.abs(f),
            np.abs(a),
            spread,
            f * a,
            counts / (counts + 4.0),
            local,
            globalvar,
            confidence,
            spread * confidence,
            spread * local,
            spread * globalvar,
        ]
    )
    return f, a, choice, wt, X


def coeff(X, y):
    return np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ y)


def train(seed):
    data = [[], []]
    for offset in (40, 44):
        for k in range(8):
            s = seed + offset + 100 * k
            old = sampler.net.prior(s, k)["old"]
            R, F, M, _, ask, _ = agent.device(s, k)
            obs, held, _ = sampler.net.observations(s, R, ask)
            ix = sampler.sample(s, F, obs, held)
            stages = [
                design(R, F, M, tuple(v[:n] for v in obs), old) for n in (288, 384)
            ]
            y = ask(F.reshape(-1, 6)[ix], ix)
            d = u.p.context(R)[1][ix]
            for block, (f, a, _, _, X) in zip(data, stages, strict=True):
                block.append((X[ix], (y - f[ix] * d) ** 2 - (y - a[ix] * d) ** 2))
    return [
        coeff(*[np.concatenate(t) for t in zip(*block, strict=True)]) for block in data
    ]


def trial(seed, k, t, r, par, n=256):
    box = {}
    original = core.gate.observe

    def interpret(key, state, R, F, M, obs, dense=False):
        old = state["old"]
        if key in ("static", "alignfree"):
            return agent.transfer(R, F, M, obs, old, dense, stay=key == "static")
        p, b, shortpick, _, V = design(R, F, M, tuple(v[:288] for v in obs), old, dense)
        f, a, choice, wt, X = design(R, F, M, obs, old, dense)
        score = V @ par[0]
        take = np.round(score, 10) > 0
        late = np.round(X @ par[1], 10) > 0
        if key == "latefree":
            return np.where(late, a, f), choice, wt
        if key == "bothfree":
            return np.where(take, b, p), shortpick, wt
        if key == "crossfree":
            return np.where(late, b, p), shortpick, wt
        assert key == "active"
        if not dense:
            box.update(f=f, a=a, p=p, b=b, take=take, latepick=late, score=score)
        else:
            np.testing.assert_array_equal(take, box["take"])
            np.testing.assert_array_equal(late, box["latepick"])
            np.testing.assert_allclose(score, box["score"], rtol=0.0, atol=2.0e-12)
        return np.where(take, a, f), choice, wt

    def extend(state, alt, info):
        f, a, choose, late, p, b = [
            box[q] for q in ("f", "a", "take", "latepick", "p", "b")
        ]
        alt.update(
            aligned=a,
            latepick=np.where(late, a, f),
            bothfirst=np.where(choose, b, p),
            latefirst=np.where(late, b, p),
            half=0.5 * (a + f),
        )
        info["learned"] = [
            len(f),
            int(choose.sum()),
            int(late.sum()),
            int(np.sum(choose != late)),
            int(np.sum(abs(a - f) > 1e-10)),
            int(np.sum(abs(state["z"] - f) > 1e-10)),
        ]

    def watch(x, kind, req, v, op, wt, views, *args, **kwargs):
        if "score" in box:
            box["public"] = core.gate.g.public(v)
            rows = box["score"].reshape(2, -1)
            scores = rows[:, v.labels].sum((0, 2))
            box["late"] = np.repeat(np.round(scores.reshape(-1, 2).sum(1), 10) > 0, 2)
        return original(x, kind, req, v, op, wt, views, *args, **kwargs)

    def after(target, groups, pred, kw, record, state):
        record["compare"].extend(EXTRA)
        req = record["req"]
        f, a, mix = pred["four"], pred["aligned"], pred["protected"]
        late = np.where(box["late"], a, f)
        pred["pairout"] = late
        np.testing.assert_array_equal(mix, pred["directfit"])

        def pairs(q):
            return q.reshape(-1, 2).any(1)

        def count(q):
            return int(q.sum())

        info = kw["info"]
        info["offer"] = [
            count(pairs((a != f) & req)),
            count(box["late"] & req) // 2,
            count(pairs((mix != f) & req)),
            count(pairs((mix != a) & req)),
            count(pairs((mix != late) & req)),
            count((mix != a) & (mix != f) & req),
            count(pairs((mix != pred["latepick"]) & req)),
            count(req) // 2,
        ]
        info["transitions"] = ledger.changes(target, groups, pred, box["public"])
        stats = []
        valid = req & record["held"] & groups.astype(bool)
        for key in (
            "fourfree",
            "alignfree",
            "latefree",
            "bothfree",
            "crossfree",
            "pairout",
            "latepick",
            "directfit",
        ):
            good = mix == target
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
            controls=("fourfree", "alignfree", "latefree", "bothfree", "crossfree"),
            interpret=interpret,
            extend=extend,
            after=after,
        )


def study(seeds):
    return [sampler.net.batch(s, trial, train) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
