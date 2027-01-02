"""Online trust updates with conditional joint reads on retained evidence."""

import json
from functools import partial
from time import perf_counter_ns as now
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_ashpointlark as a
import rtm_repair_memodaydory_stonebrookprinia as r
from rtm_repair_memodaydory_ashpointlark import fresh
from rtm_repair_memodaydory_greycreekgull import Pair

SEEDS = range(245101001, 245101005)
CONTROLS = (
    "memory",
    "direct",
    "expanded",
    "external",
    "rebuild",
    "old",
    "output",
    "action",
    "shared",
    "zero",
    "opposite",
    "static",
    "online",
    "always",
    "separate",
)


def shifted(seed, k):
    return int(fresh(seed - 100 * k, 74).permutation(4)[k // 2]) if k % 2 else 4


def augment(x, z):
    return np.column_stack([x, z, z * z, x[:, 1:9] * z[:, None]])


def fit_gate(blocks):
    return r.fit([(augment(x, z), y, z, n) for x, y, z, n in blocks])


def retain(pos, neg, post, act, y, gate):
    ids = np.flatnonzero(act < 3)
    x, mu = r.features(pos, neg, ids, post)
    z = act[ids], np.arange(len(ids))
    return augment(x[z], mu[z] * y[ids]) @ gate > 0


class State:
    def __init__(self, hist, arm, check):
        self.origin = hist.copy()
        self.log = hist.copy()
        self.parts = []
        self.arm = arm
        self.check = check
        self.count = []
        self.audit = 0

    def write(self, terms, flags, select):
        kept = terms[flags]
        self.count.extend([len(terms), len(kept)])
        self.parts.append(kept)
        if self.arm in ("direct", "external"):
            self.log = self.origin + np.concatenate(self.parts).sum(0)
        else:
            self.log += kept.sum(0)
        if self.check and len(kept):
            packed = np.concatenate(self.parts)
            saved = self.log.copy()
            policy = select(saved)
            self.log -= packed[-1]
            ref = self.origin + packed[:-1].sum(0)
            np.testing.assert_allclose(self.log, ref, atol=2e-11, rtol=0)
            np.testing.assert_array_equal(select(self.log), select(ref))
            self.log += packed[-1]
            np.testing.assert_allclose(self.log, saved, atol=2e-11, rtol=0)
            np.testing.assert_array_equal(select(self.log), policy)
            self.log = saved
            self.audit += 1


class Agent:
    def __init__(self, arm, gate, check):
        self.arm = arm
        self.gate = gate
        self.check = check
        self.groups = []

    def update(self, wt, w, both, need, act, y, req):
        self.full = int((self.target & req).sum() // 2)
        for group in self.groups:
            wt = group.update(wt, w, both, need, act, y, req)
        return wt

    def read(self, v, op, S, ix, locked, base, j):
        for group in self.groups:
            group.read(v, op, S, ix, locked, base, j)

    def report(self):
        work = sum(p.work for p in self.groups).tolist()
        return work + [
            *self.state.count,
            self.full,
            self.state.audit,
            *self.block_stats,
        ]


def waves(
    b, job, seed, k, trained, st, early, arm, check, inspect, child=75, agent=None
):
    if arm == "old":
        return r.waves(
            b, job, seed, k, trained, st, early, arm, check, inspect, child, None
        )
    w, prob, prior0, pos, loc = st
    N = len(loc)
    assert N % 16 == 0
    index = np.arange(N)
    prefix = index // 2 % 2 == 0
    pilot = (~prefix) & (index < N // 4)
    target = ~(prefix | pilot)
    ask = a.instrument(job, seed, k, N, child)
    front = np.where(early & prefix, loc, 3)
    first = ask(front)
    start = now()
    neg = a.s.a.h.channel(w._replace(d=-w.d), trained[0], "memory")
    record, counts = a.ledger(pos, neg, front, first, a.FRONT, check, arm == "external")
    hist = record.sum(0)
    state = agent.state = State(hist, arm, check)
    pre = a.distribution(hist, "memory")
    agent.target = target
    agent.block_stats = []

    def choose(values):
        return a.s.i.m.b.pick(a.s.d.score(values, prob, prior0, trained[1][2].kernel))

    def select(log):
        return choose(
            a.channels(pos, neg, a.distribution(log, "memory"), "memory", False)[0]
        )

    def interpret(log, ordinary):
        if arm in ("zero", "opposite", "shared"):
            return a.channels(pos, neg, a.distribution(log, arm), arm, False)
        if arm == "action":
            return pos, 1.0
        return ordinary

    mid = np.full(N, 3, dtype=int)
    ids = np.flatnonzero(early & pilot)
    mid[ids] = r.plan(pos, neg, ids, pre, b, arm, check)
    second = ask(mid)
    update, asked = a.ledger(pos, neg, mid, second, a.BACK, check, arm == "external")
    obs = r.terms(pos, neg, mid, second)
    use = retain(pos, neg, pre, mid, second, agent.gate)
    complete = arm in ("static", "online")
    if complete:
        use[:] = True
    state.write(obs, use, select)
    before, m0 = interpret(hist, a.channels(pos, neg, pre, arm, check))
    rows = tuple(np.where(pilot, b0, a0) for a0, b0 in zip(pos, before, strict=True))
    scale = np.where(pilot, m0, 1.0)
    act = np.minimum(front, mid)
    y = first + second
    initial = a.distribution(state.log, "memory")
    scores = 0.0
    for j in range(3):
        mask = target & (index // (N // 4) == j + 1)
        assert np.array_equal(mask[::2], mask[1::2])
        post = a.distribution(state.log, "memory")
        ordinary = a.channels(pos, neg, post, arm, check)
        choice = choose(ordinary[0])
        local, m1 = interpret(state.log, ordinary)
        for dest, src in zip(rows, local, strict=True):
            dest[..., mask] = src[..., mask]
        scale[mask] = m1
        pair = Pair(arm, check)
        tail, third = pair.request(
            ask, early & mask, choice, post, pos, neg, choose, mask
        )
        valid = tail < 3
        assert np.array_equal(valid, early & mask) and not np.any(valid & (act < 3))
        act[valid] = tail[valid]
        y[valid] = third[valid]
        terms = r.terms(pos, neg, tail, third)
        flags = retain(pos, neg, post, tail, third, agent.gate)
        allow = np.zeros(N, bool)
        allow[valid] = flags
        if arm not in ("static", "online", "always"):
            pair.target = mask & np.repeat(allow.reshape(-1, 2).any(1), 2)
        agent.groups.append(pair)
        agent.block_stats.extend(
            [len(flags), int(flags.sum()), int(pair.target.sum() // 2)]
        )
        if inspect:
            scores += a.scorelog(post, terms.sum(0))
        if j < 2:
            keep = np.full_like(flags, arm == "online") if complete else flags
            state.write(terms, keep, select)
    duration = now() - start
    assert np.array_equal(act < 3, early)
    x = job.reveal()
    v = a.s.view(x, prob, prior0)
    wt = a.direction(rows, act, y)
    first_wt = a.direction(pos, act, y) if arm == "output" else wt
    diag = []
    if inspect:
        held, tc = a.ledger(pos, neg, np.where(target, act, 3), y, a.BACK, False)
        full = hist + update.sum(0)
        diag = a.findings(
            pre,
            initial,
            a.distribution(full, "persistent"),
            a.distribution(full, "shared"),
            counts,
            asked,
            held.sum(0),
        ) + [tc]
        diag[4][0] = round(scores * 1e6)
    return (w, act, y, x), v, first_wt, wt, rows, scale, duration, diag


def episode(seed, k, n, trained, settings, policy, b, gate, arm, check=False, **kwargs):
    agent = None if arm == "old" else Agent(arm, gate, check)
    with patch.object(a, "waves", partial(waves, b)):
        return a.episode(
            seed,
            k,
            n,
            trained,
            settings,
            policy,
            arm,
            check,
            assign=shifted,
            child=75,
            agent=agent,
            **kwargs,
        )


def develop(seed, model):
    b, report, blocks = r.develop(seed, model, shifted, 75)
    gate, learn = fit_gate(blocks)
    diff = []
    for k in range(8):
        links = []
        for arm in ("memory", "static"):
            link = []
            episode(seed + 90 + 100 * k, k, 256, *model, b, gate, arm, link=link)
            links.append(link)
        diff.append(
            [int(np.count_nonzero(links[0][j] != links[1][j])) for j in (2, 3, 6, 11)]
        )
    return b, gate, report + [learn, np.sum(diff, axis=0).tolist()]


def batch(seed):
    trained = a.train(seed)
    model = a.unpack(trained["params"])
    b, gate, report = develop(seed, model)
    data = [
        r.trial(
            seed + 100 * k, k, 256, (*model, b, gate), CONTROLS, episode, shifted, 75
        )
        for k in range(8)
    ]
    return [data, trained["quality"], report]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
