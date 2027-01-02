"""Six hypotheses update after each real intervention on an unidentified transfer."""

import json

import numpy as np
import rtm_repair_memodaydory_redcliffauk as one
from rtm_repair_memodaydory_redcliffauk import (
    a,
    base,
    compress,
    d,
    grade,
    h,
    m,
    mix,
    own,
    partial,
    q,
    read,
    transfer,
    x,
)

SEEDS = range(296101001, 296101009)
MASK = np.vstack([np.zeros(4, int), np.ones(4, int), np.eye(4, dtype=int)])
MASS = np.array([0.5, 0.25] + [0.0625] * 4)


def variant(first, k, i):
    return int(a.stream(first, 138, k).permutation(8)[i]) // 2


def damage(seed, k, v):
    return [True] * 4 if v == 2 else partial(seed, k, v == 3)


def classify(flips):
    return ("clean", "single", None, None, "whole")[sum(flips)]


class Filter(base.Filter):
    def __init__(self, archive, coef, tag, certain=False, verify=True):
        if tag not in ("memory", "once") or certain:
            super().__init__(archive, coef, tag, certain, verify)
            return
        self.coef = coef
        self.err = 0.0
        self.signs = []
        self.w = MASS.copy()
        self.v = self.w.copy()
        self.b = [compress(m.initial()) for _ in self.w]
        self.ref = [m.initial() for _ in self.w] if verify else None
        for i, (table, y, bit) in enumerate(archive):
            self.advance([table[y ^ int(j)][0] for j in MASK[:, i]], bit)
        if tag == "once":
            self.b = [mix(self.w, self.b)]
            if verify:
                self.ref = [mix(self.v, self.ref)]
            self.w = self.v = np.ones(1)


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


def run(seed, k, kind, interrupt, coef, flips):
    paths = {}
    errors = []
    for tag in ("memory", "once", "separate", "single", "discard"):
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = transfer(events, k % 2, flips)
        z, err = (
            one.live(events, archive, k % 2, coef, "memory")
            if tag == "single"
            else live(events, archive, k % 2, coef, tag)
        )
        paths[tag] = (archive, logs, z)
        errors.append(err)
    archive, _, main = paths["memory"]
    controls = {j: Filter(archive, coef, j, verify=False) for j in ("once", "discard")}
    probe = Filter(archive, coef, "memory", verify=False)
    weights = [probe.w.tolist()]
    for row, mask, pack, pred, _ in main:
        obs = d.like(row, mask)
        for tag, reader in controls.items():
            pred["shared_" + tag] = read(reader.advance([obs], row[6]), mask, pack)
        probe.advance([obs] * 6, row[6])
        weights.append(probe.w.tolist())
    out = grade(paths)
    changes = certify(archive, main, coef, "memory", flips)
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=max(errors),
        revised=changes,
        weights=weights,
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
            damage(first + i, k, variant(first, k, i)),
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
