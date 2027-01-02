"""Suppress or re-enable an action bonus from recent public surprise."""

import json

import numpy as np
import rtm_repair_memodaydory_cedarmoonfinch as e
import rtm_repair_memodaydory_pinegrovewren as c
from rtm_repair_memodaydory_pinegrovewren import a, b, f, info, lut, m, q, release, x
from rtm_repair_memodaydory_springislewren import (
    MATCH,
    Frame,
    d,
    direct,
    evidence,
    external,
    initial,
    marginal,
    own,
    read,
    transition,
)

SEEDS = range(289101001, 289101009)
TICKS = (5, 9, 13, 17, 21)
TAGS = ("late", "off", "reverse", "always", "instant", "gain", "greedy", "transfer")


def gate(enabled, value, threshold):
    low, high = threshold
    if value > high:
        return False
    if value < low:
        return True
    return enabled


class Policy:
    def __init__(self, tag, heads, threshold, schedule=None):
        self.tag, self.heads, self.threshold, self.schedule = (
            tag,
            heads,
            threshold,
            schedule,
        )
        self.scores = []
        self.decisions = []
        self.used = []
        self.switched = []
        self.values = []
        self.enabled = True

    def observe(self, s, obs):
        prob = float((s * obs).sum())
        assert 0 < prob <= 1 + 1e-10
        self.scores.append(-np.log(prob))

    def assess(self):
        value = float(np.mean(self.scores[-3:]))
        self.values.append(value)
        self.enabled = gate(self.enabled, value, self.threshold)
        self.decisions.append(self.enabled)
        return self.enabled

    def __call__(self, s, pre, masks, p, bits, signs):
        n = len(signs) + 1
        assert len(self.scores) == n - 1
        if n not in TICKS:
            return x.select(p)
        on = self.assess()
        if self.tag == "greedy":
            return x.select(p)
        if self.tag == "gain":
            return c.Check(n, "memory", False)(s, pre, masks, p, bits, signs)
        pair = (bits[:2].index(bits[2]), 2)
        z = e.features(s, pre, masks, p, pair)
        best = info.first(z[2])
        if self.tag == "transfer":
            on = self.schedule[len(self.decisions) - 1]
        if self.tag in ("instant", "always"):
            on = self.tag == "always"
        active = self.tag if self.tag in ("late", "off", "reverse") else "memory"
        action = e.choose(z, self.heads, active) if on else best
        self.used.append(on)
        self.switched.append(action != best)
        return pair[action]


def live(events, flag, coef, tag, choose):
    s = initial()
    ref = initial()
    law = x.law(flag)
    signs, records = [], []
    for event in events:
        gm = marginal(s)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        p = x.forecast(gm, masks, pre[2], pre[4])
        i = x.select(p) if choose is None else choose(s, pre, masks, p, event[3], signs)
        if tag == "memory":
            alt = x.forecast(marginal(ref), masks, pre[2], pre[4])
            assert abs(alt - p).max() < 1e-10
            if choose is None:
                assert i == x.select(alt)
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        obs, post = evidence(s, mask, row)
        choose.observe(s, obs)
        ans = read(post, mask, pack)
        preds = {tag: ans}
        signs.append(row[6])
        agree = d.match(signs)
        if tag == "permanent":
            rates = np.array([0.0, 0.0, 0.42])
            z = direct(s, obs, rates)
        else:
            z, rates = transition(s, obs, agree, coef)
        if tag == "memory":
            preds["direct"] = own.answer(alt, i, row[7][1])
            ref = external(ref, obs, agree, coef)
            assert abs(ref - z).max() < 1e-10
            assert (
                q.rank(ans) == q.rank(preds["direct"])
                and abs(ans - preds["direct"]).max() < 1e-10
            )
        records.append(
            Frame(
                row,
                pack,
                mask,
                preds,
                z.tobytes(),
                float(post.sum((1, 3))[MATCH].sum()),
                marginal(post).sum((0, 2)),
                rates,
                s,
            )
        )
        s = z
    return records


def calibrate(first, coef, n=4):
    records = []
    for i in range(n):
        seed = first + i
        for k in range(8):
            rule = Policy("greedy", None, (0.0, 1.0))
            events = x.release(
                seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, x.truth(seed, k)
            )
            path = live(events, k % 2, coef, "calibration", rule)
            assert len(path) == 24 and len(rule.values) == len(TICKS)
            records.extend(rule.values)
    return np.quantile(records, [0.50, 0.75]).tolist()


def restore(path, coef, pivot, threshold, rule):
    def replay(omit):
        signal = Policy("memory", None, threshold)
        s = initial()
        signs = []
        for n, v in enumerate(path, 1):
            if n in TICKS:
                signal.assess()
            obs, _ = evidence(s, v.mask, v.row)
            signal.observe(s, obs)
            signs.append(v.row[6])
            s, _ = transition(
                s, np.ones_like(obs) if n == omit else obs, d.match(signs), coef
            )
        return signal.values, signal.decisions

    ref = (rule.values, rule.decisions)
    bad = replay(pivot)
    assert replay(None) == ref and replay(pivot) == bad and replay(None) == ref
    return sum(a != b for a, b in zip(ref[1], bad[1], strict=True))


def sample(seed, i, k, coef, heads, threshold, tag, schedule=None):
    rule = Policy(tag, heads, threshold, schedule)
    events = release(
        seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, x.truth(seed, k)
    )
    path = live(events, k % 2, coef, tag, rule)
    return rule, path


def batch(seeds, k, weights, model, bank, models, heads, threshold):
    coef = models[1]
    primary = [
        sample(seed, i, k, coef, heads, threshold, "memory")
        for i, seed in enumerate(seeds)
    ]
    rng = a.stream(seeds[0], 125, k)
    order = np.arange(len(seeds))
    while np.any(order == np.arange(len(order))):
        order = rng.permutation(len(seeds))
    result = []
    for i, seed in enumerate(seeds):
        donor = int(order[i])
        source = primary[donor][0].used
        rule, path = primary[i]
        controls = {
            tag: sample(
                seed,
                i,
                k,
                coef,
                heads,
                threshold,
                tag,
                source if tag == "transfer" else None,
            )
            for tag in TAGS
        }
        paths = {"memory": path, **{key: v for key, (_, v) in controls.items()}}
        assert controls["transfer"][0].used == source
        assert len(rule.used) == 5 and all(len(v) == 24 for v in paths.values())
        for key, vs in paths.items():
            if key != "greedy":
                assert all(vs[t - 1].row[6] == path[t - 1].row[6] for t in TICKS)
        pivot = q.v.c.pivot(seed, k)
        damage = c.prepare(paths, 5, weights, model, bank, coef, pivot)
        flag_changes = restore(path, coef, pivot, threshold, rule)
        rows, tags = c.grade(paths, damage)
        out = q.a.summary(rows, tags)
        out.update(
            kind=q.u.KINDS[(i + k) % 4],
            interrupt=(i + k) % 8 >= 4,
            damage=sum(damage),
            blocks=[q.a.summary(rows[t - 1 : t + 3], tags) for t in TICKS],
            checks=[q.a.summary([rows[t - 1]], tags) for t in TICKS],
            trigger=rule.values,
            enabled=rule.used,
            changed=rule.switched,
            donor=donor,
            received=source,
            gate_damage=flag_changes,
        )
        result.append(out)
    return result


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    models = m.fit(seeds[0] + 50000)
    heads, y = e.learn(seeds[0] + 60000, models[1])
    threshold = calibrate(seeds[0] + 70000, models[1])
    reports = [
        list(group)
        for group in zip(
            *(
                batch(seeds, k, weights, model, bank, models, heads, threshold)
                for k in range(8)
            ),
            strict=True,
        )
    ]
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [t.tolist() for t in models],
        "heads": [[v.tolist() for v in head] for head in heads],
        "rewards": y,
        "threshold": threshold,
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
