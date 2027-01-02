"""Repair one logged action without using the full trajectory as a search index."""

import json

import rtm_repair_memodaydory_dawnmeadowauk as m
from rtm_repair_memodaydory_dawnmeadowauk import a, b, e, f, h, j, rank, u, z

SEEDS = range(276701001, 276701009)
TIMES = (6, 12, 18)


def copy_state(state, signs):
    return (tuple(x.copy() for x in state), tuple(signs[-2:]))


def equal(x, y):
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def same(state, other):
    return all(equal(left, right) for left, right in zip(state, other, strict=True))


def checkpoints(old, trace, pivot):
    signs = [bit ^ int(n == pivot) for n, (_, bit) in enumerate(trace)]
    return {n: copy_state(old[n - 1][0], signs[:n]) for n in TIMES}


def repair(saved, trace, coef, model, pivot, flip):
    assert 8 <= pivot <= 20 and flip in (None, pivot)
    start = max(n for n in saved if n <= pivot)
    state, delay = saved[start]
    signs = [bit for _, bit in trace[:start]]
    assert tuple(signs[-2:]) == delay
    segment = []
    for n in range(start, len(trace)):
        info, bit = trace[n]
        gm = z.marginal(state)
        prob = h.predict(e.posterior(gm, info[0]), info, model)["memory"]
        signs.append(bit ^ int(n == flip))
        state = z.advance(state, info[0], signs, coef)
        segment.append((state, prob, gm.sum(0)))
        if n + 1 in saved:
            prev, past = saved[n + 1]
            if n >= pivot and past == tuple(signs[-2:]) and same(state, prev):
                break
            saved[n + 1] = copy_state(state, signs)
    return start, segment


def trial(seed, k, kind, interrupt, params, weights, model):
    path = m.live(seed, k, kind, interrupt, params, weights, model)
    trace = path["trace"]
    ref, bad = path["ref"], path["bad"]
    pivot = path["when"] if path["when"] is not None else 8
    coef = z.start(params, k % 2)[2]
    old = bad
    saved = checkpoints(old, trace, pivot)
    space = sum(x.nbytes for state, _ in saved.values() for x in state)
    steps = early = 0
    for flip in (None, pivot, None):
        start, segment = repair(saved, trace, coef, model, pivot, flip)
        steps += len(segment)
        end = start + len(segment)
        early += int(end < len(trace))
        assert start <= pivot < end
        old = old[:start] + segment + old[end:]
        target = ref if flip is None else bad
        for (state, p, prior), (other, q, mass) in zip(old, target, strict=True):
            assert same(state, other) and equal(p, q) and equal(prior, mass)
        for n in TIMES:
            signs = tuple(trace[t][1] ^ int(t == flip) for t in (n - 2, n - 1))
            assert same(saved[n][0], target[n - 1][0]) and signs == saved[n][1]
    linger = not same(ref[pivot + 2][0], bad[pivot + 2][0])
    late = sum(rank(ref[n][1]) != rank(bad[n][1]) for n in range(pivot + 3, len(trace)))
    report = m.grade(seed, k, kind, interrupt, path)
    report["cost"] = [
        steps,
        3 * len(trace),
        int(linger),
        int(late > 0),
        late,
        space,
        early,
    ]
    return report


def batch(seed, idx, weights, model):
    params = j.h.fit(seed)
    return [
        trial(
            seed, k, u.KINDS[(idx + k) % 4], (idx + k) % 8 >= 4, params, weights, model
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    reports = [batch(s, i, weights, model) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {"version": a.version(), "batches": reports}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
