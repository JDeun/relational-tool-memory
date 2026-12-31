"""Measure re-entry from suppressed records under weaker evidence."""

import json

import numpy as np
from rtm_repair_memodaydory_maplehilltern import (
    Filter,
    a,
    classify,
    d,
    damage,
    grade,
    h,
    live,
    m,
    mix,
    own,
    q,
    read,
    transfer,
    variant,
    x,
)

SEEDS = range(297301001, 297301009)


def adjust(p, tag):
    if tag == "half":
        return 0.5
    if tag == "smooth":
        return p
    if tag == "memory":
        return 0.0 if p < 0.45 else 1.0 if p > 0.55 else p
    return 0.0 if p < 0.25 else 1.0 if p > 0.75 else p


class Trust:
    def __init__(self, archive, coef, tag, certain=False, verify=True):
        self.bank = [
            Filter(archive, coef, j, certain, verify) for j in ("once", "discard")
        ]
        self.p = 1.0 if certain else 0.5
        self.tag = tag
        self.path = []
        self.err = 0.0
        self.verify = verify

    def prior(self):
        v = adjust(self.p, self.tag)
        states = [s.prior() for s in self.bank]
        if self.verify:
            for b, z in zip(self.bank, states, strict=True):
                b.check(z, m.marginal(mix(b.v, b.ref)))
        return v * states[0] + (1 - v) * states[1]

    def update(self, row, mask, pack):
        obs = d.like(row, mask)
        v = adjust(self.p, self.tag)
        z = np.array([(s.prior() * obs).sum() for s in self.bank])
        probs = [s.advance([obs], row[6]) for s in self.bank]
        result = read(
            mix(np.array([v, 1 - v]) * z, probs) / (z @ [v, 1 - v]), mask, pack
        )
        self.path.append(self.p)
        self.p = self.p * z[0] / (z @ [self.p, 1 - self.p])
        self.err = max(self.err, *(s.err for s in self.bank))
        snap = (tuple(b.snapshot(result) for b in self.bank), self.p, result.tobytes())
        return result, snap


def policy(events, archive, flag, coef, tag):
    state = Trust(archive, coef, tag)
    entries = []
    for event in events:
        g = state.prior()
        pre = q.tools.prepare(event, x.law(flag), g.sum(0))
        masks = q.bits(event)
        p = x.forecast(g, masks, pre[2], pre[4])
        idx = x.select(p)
        row, known = q.tools.observe(event, pre, idx)
        pack = q.v.packet(row, known, pre[2])
        mask = masks[idx]
        ans, snap = state.update(row, mask, pack)
        ref = own.answer(p, idx, row[7][1])
        state.err = max(state.err, float(abs(ans - ref).max()))
        assert state.err < 1e-10 and q.rank(ans) == q.rank(ref)
        entries.append((row, mask, pack, {"memory": ans, "direct": ref}, snap))
    return entries, state


def restore(archive, flips, main, coef):
    fixed = [(t, y ^ int(e), b) for (t, y, b), e in zip(archive, flips, strict=True)]

    def replay(z, known):
        reader = Trust(z, coef, "memory", known, False)
        return [reader.update(*v[:3])[1] for v in main]

    before = [v[-1] for v in main]
    good = replay(fixed, True)
    assert before == replay(archive, False) and good == replay(fixed, True)
    return sum(
        q.rank(np.frombuffer(l[-1])) != q.rank(np.frombuffer(r[-1]))
        for l, r in zip(before, good, strict=True)
    )


def run(seed, k, kind, interrupt, coef, flips):
    paths = {}
    errors = []
    for tag in ("memory", "wide", "smooth", "half", "six", "once", "discard"):
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        archive, logs = transfer(events, k % 2, flips)
        if tag in ("memory", "wide", "smooth", "half"):
            z, agent = policy(events, archive, k % 2, coef, tag)
            if tag == "memory":
                curve = agent.path + [agent.p]
            err = agent.err
        else:
            z, err = live(
                events, archive, k % 2, coef, "memory" if tag == "six" else tag
            )
        paths[tag] = (archive, logs, z)
        errors.append(err)
    archive, _, main = paths["memory"]
    control = Trust(archive, coef, "smooth", verify=False)
    ignore = Filter(archive, coef, "discard", verify=False)
    for row, mask, pack, pred, _ in main:
        pred["shared_smooth"] = control.update(row, mask, pack)[0]
        pred["shared_discard"] = read(
            ignore.advance([d.like(row, mask)], row[6]), mask, pack
        )
    out = grade(paths)
    resume = next((j for j in range(1, 20) if curve[j - 1] < 0.45 <= curve[j]), 20)
    tail = [20 - resume]
    for key in ("memory", "shared_smooth", "shared_discard"):
        tail.append(
            sum(
                int(row[4][q.rank(pred[key])] == row[1].checked)
                for row, _, _, pred, _ in main[resume:]
            )
        )
    changes = restore(archive, flips, main, coef)
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=max(errors),
        revised=changes,
        trust=curve,
        resume=resume,
        tail=tail,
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
