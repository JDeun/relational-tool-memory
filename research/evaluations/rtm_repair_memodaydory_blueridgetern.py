"""Allocate exactly twelve wider updates, then repair an unknown past sign."""

import json

import numpy as np
import rtm_repair_memodaydory_cedartidepipit as r

SEEDS = range(278701001, 278701009)


def information(post, order):
    p = post[order]

    def weighted_entropy(v):
        v = v[v > 0]
        return float(-v @ np.log(v / v.sum())) if len(v) else 0.0

    tail = p[4:].sum(0)
    delta = weighted_entropy(p[2:].sum(0)) - sum(
        weighted_entropy(t) for t in (p[2], p[3], tail)
    )
    assert delta >= -1e-12
    return np.round([max(0.0, delta), p[2:4].sum()], 10)


class Budget:
    def __init__(self, name, cut, draw, step=0, spent=0):
        self.name, self.cut, self.draw = name, cut, draw
        self.step, self.spent = step, spent
        self.scores = []
        self.decisions = []

    def fresh(self, step=0, spent=0):
        return Budget(self.name, self.cut, self.draw, step, spent)

    def __call__(self, post, order):
        v = information(post, order)
        self.scores.append(v)
        left = 12 - self.spent
        remain = 24 - self.step
        assert 0 <= left <= remain and remain > 0
        want = {
            "memory": v[0] > self.cut[0],
            "mass": v[1] > self.cut[1],
            "random": self.step in self.draw,
            "alternate": self.step % 2 == 1,
        }[self.name]
        bit = int(left > 0 and (left == remain or want))
        self.decisions.append(bit)
        self.spent += bit
        self.step += 1
        return 2 + 2 * bit


def calibration(first, weights, model, n=8):
    scores = []
    for i, seed in enumerate(range(first, first + n)):
        params = r.j.h.fit(seed)
        for k in range(8):
            rule = Budget("alternate", (0, 0), ())
            path = r.live(
                seed,
                k,
                r.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                params,
                weights,
                model,
                rule,
            )
            assert rule.spent == 12 and all(not row[1].done for row, _ in path["logs"])
            scores.extend(rule.scores)
    return np.round(np.median(scores, axis=0), 10)


def external(initial, trace, coef, rule, ref):
    full = r.expand(initial)
    history = rule.fresh()
    signs = []
    for (info, bit), (target, _) in zip(trace, ref, strict=True):
        ev = info[0]
        mass = full * ev[:, None, None, None, None, None, :]
        mass /= mass.sum()
        table = mass.reshape(10, 2, -1, 2).sum(2)
        det = np.column_stack([table[:, 0], table[:, 1].sum(1)])
        slot = r.split(det, history)
        assert np.array_equal(slot, target[1])
        signs.append(bit)
        full = r.project(r.j.update(full, ev, signs, coef, "direct"), slot)
        assert abs(r.expand(target) - full).sum() < 1.0e-9
    assert rule.decisions == history.decisions


def snapshot(state, spent, signs):
    return tuple(x.copy() for x in state), spent, tuple(signs[-2:])


def save(points, trace, bad, pivot):
    history = [v ^ int(t == pivot) for t, (_, v) in enumerate(trace)]
    return {
        n: snapshot(bad[n - 1][0], sum(len(s[2]) == 5 for s, _ in bad[:n]), history[:n])
        for n in points
    }


def suffix(initial, trace, coef, model, rule, flip, pivot, saved):
    start = max([0] + [n for n in saved if n <= pivot])
    state, spent, delay = saved[start] if start else (initial, 0, ())
    budget = rule.fresh(start, spent)
    signs = [0] * (start - len(delay)) + list(delay)
    out = []
    for n in range(start, len(trace)):
        info, bit = trace[n]
        p = r.read(state, info, model)["memory"]
        signs.append(bit ^ int(n == flip))
        state = r.advance(state, info[0], signs, coef, budget)
        out.append((state, p))
        if n + 1 in saved:
            saved[n + 1] = snapshot(state, budget.spent, signs)
    assert budget.spent == 12
    return start, out


def repair(initial, trace, coef, model, rule, ref, pivot):
    external(initial, trace, coef, rule, ref)
    bad = r.replay(initial, trace, coef, model, rule.fresh(), pivot)
    result = [pivot]
    for points in ((6,), (6, 12, 18)):
        saved = save(points, trace, bad, pivot)
        size = sum(v.nbytes for state, _, _ in saved.values() for v in state)
        old = bad
        steps = work = 0
        for flip in (None, pivot, None):
            start, out = suffix(initial, trace, coef, model, rule, flip, pivot, saved)
            old = old[:start] + out
            steps += len(out)
            work += sum(len(s[2]) for s, _ in out)
            target = ref if flip is None else bad
            r.equal(old, target)
            for n, (s, total, bits) in saved.items():
                assert r.fingerprint(s) == r.fingerprint(target[n - 1][0])
                assert total == sum(len(state[2]) == 5 for state, _ in target[:n])
                assert bits == tuple(
                    trace[t][1] ^ int(t == flip) for t in (n - 2, n - 1)
                )
        result.extend([steps, work, size])
    return bad, result


def trial(seed, k, kind, interrupt, params, weights, model, cut):
    draw = set(r.a.stream(seed, 104, k).choice(24, 12, replace=False))
    rules = {
        name: Budget(name, cut, draw)
        for name in ("memory", "mass", "random", "alternate")
    }
    details = []

    def check(initial, trace, coef, model, rule, ref, unused):
        assert len(trace) == 24 and rule.step == 24
        pivot = int(r.a.stream(seed, 105, k).integers(24))
        bad, result = repair(initial, trace, coef, model, rule, ref, pivot)
        details.extend(result)
        return bad

    ans = r.compare(seed, k, kind, interrupt, params, weights, model, rules, check)
    assert all(v.spent == 12 and v.step == 24 for v in rules.values())
    ans["repair"] = details
    ans["differ"] = {
        name: sum(
            x != y for x, y in zip(v.decisions, rules["memory"].decisions, strict=True)
        )
        for name, v in rules.items()
    }
    return ans


def batch(seed, idx, weights, model, cut):
    params = r.j.h.fit(seed)
    return [
        trial(
            seed,
            k,
            r.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            params,
            weights,
            model,
            cut,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = r.f.develop(seeds[0] + 30000, 4)
    before = r.f.snapshot(weights)
    model = r.b.reader(seeds[0] + 40000, weights)
    cut = calibration(seeds[0] + 50000, weights, model)
    reports = [batch(s, i, weights, model, cut) for i, s in enumerate(seeds)]
    assert before == r.f.snapshot(weights)
    return {"version": r.a.version(), "batches": reports, "fit": cut.tolist()}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
