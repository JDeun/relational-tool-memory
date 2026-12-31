"""One unknown bit is wrong in half the bundles. Evaluate five interpretations."""

import json

import numpy as np
import rtm_repair_memodaydory_rainbirchtern as base
from rtm_repair_memodaydory_rainbirchtern import (
    a,
    assignment,
    collect,
    compress,
    d,
    grade,
    h,
    m,
    mix,
    own,
    q,
    read,
    x,
)

SEEDS = range(294301001, 294301009)


class Filter(base.Filter):
    def __init__(self, archive, coef, tag, certain=False, verify=True):
        if tag != "memory" or certain:
            super().__init__(archive, coef, tag, certain or tag == "retain", verify)
            return
        self.coef = coef
        self.err = 0.0
        self.signs = []
        self.w = np.array([0.5, 0.125, 0.125, 0.125, 0.125])
        self.v = self.w.copy()
        self.b = [compress(m.initial()) for _ in self.w]
        self.ref = [m.initial() for _ in self.w] if verify else None
        for i, (table, y, bit) in enumerate(archive, 1):
            self.advance([table[y ^ int(j == i)][0] for j in range(5)], bit)
        self.b = [mix(self.w, self.b)]
        if verify:
            self.ref = [mix(self.v, self.ref)]
        self.w = self.v = np.ones(1)


def partial(seed, k, corrupt):
    idx = int(a.stream(seed, 134, k).integers(4))
    return [bool(corrupt and i == idx) for i in range(4)]


def transfer(stream, flag, flips):
    raw, logs = collect(stream, flag, False)
    return [(t, y ^ int(e), b) for (t, y, b), e in zip(raw, flips, strict=True)], logs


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


def run(seed, k, kind, interrupt, coef, corrupt):
    paths = {}
    errors = []
    flips = partial(seed, k, corrupt)
    for tag in ("memory", "discard", "separate", "whole", "retain"):
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = transfer(events, k % 2, flips)
        entries, error = live(events, archive, k % 2, coef, tag)
        paths[tag] = archive, logs, entries
        errors.append(error)
    out = grade(paths)
    changes = {tag: certify(z, e, coef, tag, flips) for tag, (z, _, e) in paths.items()}
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=corrupt,
        error=max(errors),
        changes=changes,
        affected=flips,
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
