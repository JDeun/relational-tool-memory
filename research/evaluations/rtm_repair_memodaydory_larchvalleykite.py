"""All-role guarantees for a complete policy and the observed answer."""

import json

import numpy as np
import rtm_repair_memodaydory_flintcoastwren as a
from rtm_repair_memodaydory_ambercloudlark import unpack
from rtm_repair_memodaydory_flintcoastwren import b, c, joint, z
from rtm_repair_memodaydory_hazelgrovesnipe import m

SEEDS = range(157201001, 157201005)


def train(seed, n=2048):
    p, _, plan, R, _ = z.y.d.train(seed, False)
    base = m.Model(p, None, plan, R, 1.0)
    bank = z.tree.build(z.y.Model(base, 0, None, None))
    lookup = bank[0].reshape(-1, 3, 2).sum(-1) / b.ALPHA
    (tags, stream), _ = a.generate(seed + 30000, n, a.ENV[1])
    _, idx = z.history(stream, plan, n)
    _, end = c.execute(next(stream), plan._replace(gain=plan.gain[:4]))
    likes = z.evidence(lookup, idx)
    cur = z.evidence(lookup, end)
    fits = []
    for lam, eps in a.ENV:
        prior = R.ravel() * (1 - lam) + lam * a.PAIR
        past, g, log = z.records(likes, tags, prior, eps)
        w, v = z.em(past.prod(0) * np.einsum("nki,ni->nk", g, cur))
        fits.append((v + log.sum(), prior, eps, w))
    i = int(np.argmax([r[0] for r in fits]))
    _, prior, eps, w = fits[i]
    return (p, plan, lookup, prior, eps, w), i


def masses(v, roles):
    arms = []
    for role in roles.transpose(1, 0, 2):
        xyzt = joint.x.coords(v, role.reshape(-1, 3, 3) / np.outer(b.ALPHA, b.ALPHA))
        arms.append(b.a.expand(b.a.mass(xyzt[1], xyzt[2], xyzt[3], xyzt[0])))
    return np.stack(arms, 1)


def certificate(end, obs, coin, roles):
    values = []
    lower = []
    for j in range(2):
        branches = []
        for x in end[1:]:
            t = end[0].copy()
            t[:, j] = x[:, j]
            branches.append(masses(t, roles))
        mass = np.concatenate(branches, 2)
        policy = mass.sum(1).argmax(-1)
        den = mass.sum((2, 3))
        values.append(mass.max(-1).sum(-1) / den)
        lower.append(
            np.take_along_axis(mass, policy[:, None, :, None], axis=-1).sum((2, 3))
            / den
        )
    left = np.all(lower[0] > values[1] + 1e-11, axis=1)
    right = np.all(lower[1] > values[0] + 1e-11, axis=1)
    tie = np.all(obs == 2, axis=1)
    assert not np.any(left & right)
    return (left | right | tie), np.where(tie, coin, right).astype(int)


def fixed_vote(v, sig, roles):
    view = masses(v, roles)
    axis = sig[:, 0] * 4 + sig[:, 1]
    scores = view[np.arange(len(axis)), :, axis, :]
    top = scores.argmax(2)
    sep = np.diff(np.sort(scores)[:, :, -2:], axis=2)[:, :, 0]
    ok = np.all((top == top[:, 0, None]) & (sep > scores.sum(2) * 1e-11), axis=1)
    return ok, np.column_stack([top[:, 0] >= 2, top[:, 0] % 2 == 1])


def prior(table, idx, tags, r, eps, w, new, rows):
    if new:
        return z.prior(np.broadcast_to(w, (len(rows), 4)), rows)
    past = z.evidence(table, idx[:6])
    weight = np.broadcast_to(w, (len(rows), 4))
    for j, like in enumerate(past):
        g, _ = z.session(like, tags[j], r, eps)
        weight = z.normalize(weight * np.einsum("nki,ni->nk", g, like[7]))
    return z.prior(weight, rows)


def trial(seed, k, model, n=512):
    p, plan, table, r, eps, w = model
    new = bool(k % 2)
    (tags, stream), _ = a.generate(seed, n, a.ENV[k // 4], bool((k // 2) % 2))
    buf, idx = z.history(stream, plan, n)
    save = buf.copy()
    t = next(stream)
    _, ad = b.prefix(t, plan)
    obs = c.symbol(*t.read(5))
    coin = t.coins[5][:, 0]
    end = b.ending(plan, ad, obs, p)
    rows, _ = z.session(z.evidence(table, idx[-1]), tags[-1], r, eps)
    roles = rows[:, [0, 1, 3]]
    ok, win = certificate(end, obs, coin, roles)
    hist = []
    for edit in range(4):
        if edit:
            buf[5, 7, 0] ^= 32
            idx[5] = unpack(buf[5])

        def subset(mask):
            return prior(
                table, idx[:, :, mask], tags[:, :, mask], r, eps, w, new, rows[mask]
            )

        pick = win.copy()
        todo = ~ok
        if todo.any():
            pick[todo] = joint.select(
                tuple(v[todo] for v in end), subset(todo), obs[todo], coin[todo]
            )[0]
        step = c.step(t, 5, pick)
        v = z.e.moments(plan, ad * 7 + step.digit)
        sig = b.observe_target(t)
        skip, vote = fixed_vote(v, sig, roles)
        if not skip.all():
            vote[~skip] = b.joint(m.normalize(v[~skip], subset(~skip)), sig[~skip])
        # The reference reconstructs all role probabilities after the decision.
        past, g, _ = z.records(z.evidence(table, idx), tags, r, eps)
        weight = np.broadcast_to(w, (n, 4)) if new else z.normalize(w * past.prod(0))
        direct = z.prior(weight, g)
        q = z.action(t, ad, obs, p, plan, direct)
        matched = c.step(t, 5, q)
        np.testing.assert_array_equal(q, pick)
        np.testing.assert_array_equal(matched.reply, step.reply)
        np.testing.assert_array_equal(
            vote, m.direct_vote(m.normalize(v, direct), sig)[0]
        )
        hist.append((buf.copy(), direct, pick, step.reply, vote))
        if edit == 0:
            pred = {"memory": (vote, b.decode(m.normalize(v, direct), sig)[1])}
            pred["direct"] = m.direct_vote(m.normalize(v, direct), sig)
            for key, pp in [
                ("current", z.prior(np.broadcast_to(w, (n, 4)), g)),
                ("fresh", rows[:, 3]),
            ]:
                alt = c.step(t, 5, z.action(t, ad, obs, p, plan, pp))
                pred[key] = b.decode(
                    m.normalize(z.e.moments(plan, ad * 7 + alt.digit), pp), sig
                )
            skipped = [int(gate.sum()) for gate in (ok, skip, ok & skip)]
    for left, right in zip(hist[:2], hist[2:]):
        for x, y in zip(left, right):
            np.testing.assert_array_equal(x, y)
    assert np.array_equal(save, hist[2][0])
    changed = [int((hist[0][k] != hist[1][k]).sum()) for k in (2, 4)]
    if new:
        assert sum(changed) == 0
    assert t.calls == (5 + 8 + 2) * n
    return {"scores": m.scores(t, pred), "skip": skipped, "changed": changed}


def batch(seed):
    model, index = train(seed)
    return [index, [trial(seed + k * 100, k, model) for k in range(8)]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
