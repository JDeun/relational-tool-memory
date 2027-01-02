"""A 112-state filter that merges only observationally equivalent futures."""

import json

import numpy as np
from rtm_repair_memodaydory_fairmistowl import (
    a,
    assignment,
    collect,
    d,
    h,
    m,
    own,
    q,
    x,
)

SEEDS = range(294101001, 294101009)
ACTIVE = np.delete(np.arange(10), 3)
FIRST, SECOND = m.GROUP[1:3, ACTIVE]
LABEL = np.concatenate([ACTIVE, FIRST, np.arange(10)])


def compress(full):
    out = np.empty((2, 28, 2))
    out[:, :9] = full[0][:, ACTIVE]
    out[:, 9:18] = full[1][:, ACTIVE]
    out[:, 18:] = full[2][:, np.argsort(m.GROUP[2])] + full[3]
    out[:, 21] += full[0, :, 3] + full[1, :, 3]
    return out


def marginal(b):
    g = b[:, 18:].copy()
    g[:, ACTIVE] += b[:, :9]
    g[:, FIRST] += b[:, 9:18]
    return g


def propagate(b, p, match, coef):
    w = marginal(p).sum((0, 2))
    old = marginal(b).sum((0, 2))
    feature = np.array([1.0, w @ w, abs(w - old).sum(), match])
    u, v, z = 1 / (1 + np.exp(-m.LOGIT - feature @ coef.numpy()))
    branch = p[:, 9:18] * v
    t = p.copy()
    t[:, :9] *= 1 - u
    t[:, 9:18] = (1 - v) * p[:, 9:18] + u * p[:, :9]
    t[:, 18 + ACTIVE] += branch / 2
    t[:, 18 + SECOND] += branch / 2
    return (1 - z) * t + z * t[..., ::-1]


def mix(weights, states):
    return np.einsum("i,i...->...", weights, np.stack(states))


def read(g, mask, pack):
    return (g[0] + q.swap(g[1], mask)).ravel() @ pack[2]


class Filter:
    def __init__(self, archive, coef, tag, certain=False, verify=True):
        self.coef = coef
        self.err = 0.0
        self.signs = []
        self.w = np.array([1.0, 0.0] if certain else [0.5, 0.5])
        self.v = self.w.copy()
        self.b = [compress(m.initial()) for _ in self.w]
        self.ref = [m.initial() for _ in self.w] if verify else None
        for table, y, bit in archive:
            obs = [table[y][0], table[1 - y][0]]
            if tag == "discard":
                obs = [np.ones_like(t) for t in obs]
            self.advance(obs, bit)
        if tag != "separate":
            self.b = [mix(self.w, self.b)]
            if verify:
                self.ref = [mix(self.v, self.ref)]
            self.w = self.v = np.ones(1)

    def check(self, left, right):
        delta = float(abs(np.asarray(left) - right).max())
        assert delta < 1e-10
        self.err = max(self.err, delta)

    def prior(self):
        return marginal(mix(self.w, self.b))

    def advance(self, obs, bit):
        self.signs.append(bit)
        sign = d.match(self.signs)
        mass = [b * l[:, LABEL] for b, l in zip(self.b, obs, strict=True)]
        norm = np.array([z.sum() for z in mass])
        assert norm.min() > 0
        post = [z / n for z, n in zip(mass, norm, strict=True)]
        self.w = self.w * norm
        self.w = self.w / self.w.sum()
        result = marginal(mix(self.w, post))
        self.b = [
            propagate(b, p, sign, self.coef) for b, p in zip(self.b, post, strict=True)
        ]
        if self.ref is not None:
            ev = [m.expand(t) for t in obs]
            raw = [s * l for s, l in zip(self.ref, ev, strict=True)]
            total = np.array([z.sum() for z in raw])
            self.check(norm, total)
            self.v = self.v * total
            self.v = self.v / self.v.sum()
            self.check(self.w, self.v)
            direct = m.marginal(
                mix(self.v, [z / t for z, t in zip(raw, total, strict=True)])
            )
            self.check(result, direct)
            self.ref = [
                m.external(s, l, sign, self.coef)
                for s, l in zip(self.ref, ev, strict=True)
            ]
            for state, full in zip(self.b, self.ref, strict=True):
                self.check(state, compress(full))
        return result

    def snapshot(self, answer):
        return (
            np.stack(self.b).tobytes(),
            self.w.tobytes(),
            tuple(self.signs),
            answer.tobytes(),
        )


def live(events, archive, flag, coef, tag):
    state = Filter(archive, coef, tag)
    law = x.law(flag)
    entries = []
    for event in events:
        gm = state.prior()
        ref = m.marginal(mix(state.v, state.ref))
        state.check(gm, ref)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        p = x.forecast(gm, masks, pre[2], pre[4])
        alt = x.forecast(ref, masks, pre[2], pre[4])
        state.check(p, alt)
        i = x.select(p)
        assert i == x.select(alt)
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        post = state.advance([d.like(row, mask)] * len(state.w), row[6])
        ans = read(post, mask, pack)
        direct = own.answer(alt, i, row[7][1])
        state.check(ans, direct)
        assert q.rank(ans) == q.rank(direct)
        entries.append(
            (row, mask, pack, {"memory": ans, "direct": direct}, state.snapshot(ans))
        )
    return entries, state.err


def certify(archive, entries, coef, tag, flips):
    fixed = [
        (t, y ^ int(e), bit) for (t, y, bit), e in zip(archive, flips, strict=True)
    ]

    def replay(source, certain):
        state = Filter(source, coef, tag, certain, False)
        result = []
        for row, mask, pack, _, _ in entries:
            z = state.advance([d.like(row, mask)] * len(state.w), row[6])
            ans = read(z, mask, pack)
            result.append(state.snapshot(ans))
        return result

    before = [v[-1] for v in entries]
    good = replay(fixed, True)
    assert before == replay(archive, False) and good == replay(fixed, True)
    return sum(
        q.rank(np.frombuffer(l[-1])) != q.rank(np.frombuffer(r[-1]))
        for l, r in zip(before, good, strict=True)
    )


def grade(paths):
    own.grade(
        [logs + [(v[0], v[3]) for v in entries] for _, logs, entries in paths.values()]
    )
    main = paths["memory"][2]
    routes = {key: (0, key) for key in main[0][3]}
    routes.update({tag: (j, "memory") for j, tag in enumerate(paths) if j})
    rows = [
        q.v.c.record([(v[0], v[3]) for v in frames], routes, False, n)
        for n, frames in enumerate(zip(*(p[2] for p in paths.values()), strict=True))
    ]
    return q.a.summary(rows, tuple(routes))


def run(seed, k, kind, interrupt, coef, corrupt):
    paths = {}
    errors = []
    for tag in ("memory", "discard", "separate"):
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = collect(events, k % 2, corrupt)
        entries, error = live(events, archive, k % 2, coef, tag)
        paths[tag] = archive, logs, entries
        errors.append(error)
    out = grade(paths)
    changes = {
        tag: certify(z, e, coef, tag, [corrupt] * 4) for tag, (z, _, e) in paths.items()
    }
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=corrupt,
        error=max(errors),
        changes=changes,
    )
    return out


def batch(first, i, coef):
    return [
        run(
            first + i,
            k,
            q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            assignment(first, k)[i],
        )
        for k in range(8)
    ]


def study(seeds):
    assert len(seeds) == 8 and list(seeds) == list(range(seeds[0], seeds[0] + 8))
    fit = m.fit(seeds[0] + 50000)
    reports = [batch(seeds[0], i, fit[1]) for i in range(8)]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in fit],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
