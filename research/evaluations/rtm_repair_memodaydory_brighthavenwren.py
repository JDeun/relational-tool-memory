"""Learn downstream Brier improvements from independently observed development outcomes."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_copperridgeauk as sampler
import rtm_repair_memodaydory_sunwardwillow as ledger
from rtm_repair_memodaydory_amberstreamfinch import agent, core, gate, u
from rtm_repair_memodaydory_willowdawntern import stream, swap, wiring

SEEDS = range(222301001, 222301005)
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


def development(seed, k):
    """Only the 64 fresh development calls reveal their realized destination."""
    old = False
    regime = None
    if regime is None:
        regime = (seed + k - 1) % 4
    R, law = agent.u.m.observed(seed + (6000 if old else 12000), k, 32, 0.16)
    n = R.shape[0] * R.shape[1]
    F = np.random.default_rng(seed + (10000 if old else 19000)).choice(
        [False, True], size=(n, 6)
    )
    attr = stream(seed, 2 if old else 3).choice([False, True], size=(n, 8))
    u, v = wiring(seed)
    w = stream(seed, 7).choice([j for j in range(6) if j not in (u, v)])
    j0, j1 = stream(seed, 4).choice(8, size=2, replace=False)
    mode = 0 if old else regime
    j = j0
    extra = stream(seed, 20)
    third = int(extra.choice([i for i in range(8) if i not in (j0, j1)]))
    other = int(extra.choice([i for i in range(6) if i not in (u, v, w)]))

    def signal(bits, row):
        h = attr[row, j]
        x = 1.0 - 2.0 * bits
        g = x[:, u]
        h2 = x[:, v] * x[:, w]
        b = 1.0 - 2.0 * attr[row, j1]
        c = 1.0 - 2.0 * attr[row, third]
        if mode == 3:
            return (
                0.39 * (1.0 - 2.0 * h) * g + 0.33 * b * h2 + 0.24 * c * b * x[:, other]
            )
        if mode == 2:
            return 0.42 * (1.0 - 2.0 * h) * g + 0.32 * b * h2 + 0.22 * c * x[:, other]
        if mode == 1:
            return 0.51 * (1.0 - 2.0 * h) * g + 0.43 * b * h2
        return np.where(h, -0.21 * g + 0.65 * h2, 0.70 * g + 0.24 * h2)

    base = law.reshape(n, -1)
    inv = swap(law).reshape(n, -1)

    def dist(bits, row):
        q = (1.0 - signal(bits, row)[:, None]) * 0.5
        return base[row] + q * (inv[row] - base[row])

    labels = np.argsort(-R.reshape(n, -1), axis=1, kind="stable")[:, :2]
    draw = stream(seed, 5 if old else 8)

    left, right = agent.mapping(seed, k)

    def call(bits, row, report=False):
        prob = dist(np.roll(bits, -right, axis=-1), row)
        col = (prob.cumsum(1) < draw.random(len(bits))[:, None]).sum(1)
        y = (col == labels[row, 0]).astype(int) - (col == labels[row, 1]).astype(int)
        if report:
            return y, col
        return y

    return (
        R,
        np.roll(F.reshape(*R.shape[:2], 6), right, axis=-1),
        np.roll(attr, left, axis=-1),
        call,
    )


def gain(p, q, y):
    assert len(p) == len(q) == len(y)
    i = np.arange(len(p))
    return q[i, y] - p[i, y] + 0.5 * np.sum((p - q) * (p + q), axis=1)


def compress(p, labels):
    a = np.take_along_axis(p, labels, axis=1)
    return np.column_stack([a, 1 - a.sum(1)])


def train(seed):
    rows = []
    for offset in (40, 44):
        for k in range(8):
            s = seed + offset + 100 * k
            old = sampler.net.prior(s, k)["old"]
            R, F, M, ask = development(s, k)
            obs, held, _ = sampler.net.observations(s, R, ask)
            ix = sampler.sample(s, F, obs, held)
            f, a, _, _, X = design(R, F, M, obs, old)
            history = core.sensor.current.plan.changes(s, k)[0][3][0]
            lo, hi = u.p.branches(R, history)
            p, q = [u.p.route(lo, hi, z).reshape(len(f), -1)[ix] for z in (f, a)]
            labels = np.argsort(-R.reshape(len(f), -1), axis=1, kind="stable")[ix, :2]
            y, col = ask(F.reshape(-1, 6)[ix], ix, True)
            d = u.p.context(R)[1][ix]
            coarse = gain(
                compress(p, labels),
                compress(q, labels),
                np.where(y == 1, 0, np.where(y == -1, 1, 2)),
            )
            delta = gain(p, q, col)
            assert np.max(abs(delta)) <= 1.0 + 1.0e-12
            rows.append(
                (X[ix], delta, (y - f[ix] * d) ** 2 - (y - a[ix] * d) ** 2, coarse)
            )
    X, v, g, h = [np.concatenate(t) for t in zip(*rows, strict=True)]
    return [coeff(X, y) for y in (v, g, h)] + [
        np.r_[v.mean(), np.zeros(X.shape[1] - 1)]
    ]


def trial(seed, k, t, r, par, n=256):
    box = {}
    original = core.gate.observe

    def interpret(key, state, R, F, M, obs, dense=False):
        old = state["old"]
        if key in ("static", "alignfree"):
            return agent.transfer(R, F, M, obs, old, dense, stay=key == "static")
        f, a, choice, wt, X = design(R, F, M, obs, old, dense)
        score = X @ par[0]
        take = np.round(score, 10) > 0
        late, coarse, constant = [np.round(X @ b, 10) > 0 for b in par[1:]]
        if key == "latefree":
            return np.where(late, a, f), choice, wt
        if key == "bothfree":
            return np.where(coarse, a, f), choice, wt
        if key == "crossfree":
            return np.where(constant, a, f), choice, wt
        assert key == "active"
        if not dense:
            box.update(
                f=f, a=a, p=coarse, b=constant, take=take, latepick=late, score=score
            )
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
            bothfirst=np.where(p, a, f),
            latefirst=np.where(b, a, f),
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
