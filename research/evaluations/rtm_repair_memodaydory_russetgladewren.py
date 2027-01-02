"""Pre-response selection by expected current value plus learned downstream value."""

import json

import numpy as np
from rtm_repair_memodaydory_goldsandpipit import (
    Exact,
    Mix,
    a,
    classify,
    counts,
    evaluate,
    initial,
    m,
    moments,
    prepare,
    q,
    release,
    replay,
    schedule,
    score,
    services,
    transfer,
    transition,
    votes,
    x,
)
from rtm_repair_memodaydory_mornstonefinch import represent
from rtm_repair_memodaydory_riverfirtern import cell, posterior
from rtm_repair_memodaydory_riverfirtern import train as neural

SEEDS = range(318501001, 318501009)


def design(b, ref, hidden, flag, event, pre, masks):
    reps = represent(ref, b, hidden, flag)
    tab, _ = votes(b.v.sum(0), masks, pre)
    mass = tab.max(2).sum(1)
    gap = float(mass[2] - mass[0])
    contrast = np.r_[gap, event[3][2] - event[3][0], (tab[2] - tab[0]).ravel()]
    features = {key: np.outer(contrast, col).ravel() for key, col in reps.items()}
    return features, gap


def pick(weights, features, gap):
    def act(tag, key):
        return int(gap + features[tag] @ weights[key] > 1e-12)

    policy = {key: act(key, key) for key in weights}
    policy.update(
        blind=act("nostore", "memory"), greedy=int(gap > 1e-12), zero=0, other=1
    )
    return policy


def collect(seed, k, kind, interrupt, coef, flips, models, arm, fit):
    turn, horizon = 4, 7
    hidden = np.zeros((2, 9, 4))
    audit = []
    events = release(
        seed, k, kind, interrupt, x.truth(seed, k), seed, schedule(seed, k), audit
    )
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    b = Mix(p, ar, models["memory"], "memory")
    ref = Exact(p, ar, models["memory"])
    bank = (
        {
            tag: Mix(p, ar, models["memory"], tag)
            for tag in ("erase", "reset", "readout")
        }
        if not fit
        else {}
    )
    fixed = moments(p)
    entries = []
    prob = []
    error = nll = 0.0
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _dup = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        if t == turn:
            features, instant = design(b, ref, hidden, k % 2, event, pre, masks)
            policy = {} if fit else pick(models["coef"], features, instant)
            mark = (hidden.tobytes(), ref.p.tobytes(), b.v.tobytes(), tuple(b.last))
            i = arm * 2
        elif turn < t <= turn + horizon:
            i = 0
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        y = b.see(row, mask, pack)
        f, check, *_ = posterior(ref, row, mask, pack)
        if t < turn:
            for j, mode in enumerate(("memory", "late")):
                _, hidden[j] = cell(f, hidden[j], models["neural"], mode)
        y0, fixed, _, _ = transition(fixed, row, mask, pack)
        answers = {"memory": y, "direct": check, "fixed": y0}
        for tag, obj in bank.items():
            answers[tag] = obj.see(row, mask, pack)
        error = max(
            error,
            float(abs(check - y).max()),
            float(abs(b.v - np.stack([moments(z) for z in ref.p])).max()),
            float(abs(b.belief - ref.belief).max()),
        )
        assert error < 1e-10 and q.rank(y) == q.rank(check)
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, answers, b.snap(y)))
    return (
        ar,
        logs,
        entries,
        error,
        prob,
        nll,
        features,
        audit[4:],
        policy,
        mark,
        instant,
    )


def run(seed, k, kind, interrupt, coef, flips, models, fit=False):
    paths = [
        collect(seed, k, kind, interrupt, coef, flips, models, i, fit) for i in range(2)
    ]
    u, v = paths
    assert u[8:] == v[8:] and [e[4] for e in u[2][:4]] == [e[4] for e in v[2][:4]]
    assert all(np.array_equal(u[6][key], v[6][key]) for key in u[6])
    assert [p[2][4][0][2] for p in paths] == [0, 2]
    choices = u[8]
    best = choices.get("memory", 0)
    ar, _, entries, _, prob, nll, *_ = paths[best]
    error = max(p[3] for p in paths)
    routes = {key: (best, key) for key in entries[0][3]}
    routes.update({key: (idx, "memory") for key, idx in choices.items()})
    routes.update(zero=(0, "memory"), other=(1, "memory"))
    out, rows = score([(p[1], p[2]) for p in paths], routes)
    c = counts(rows, paths, 4, 7, True)
    if fit:
        return u[6], c[6] - c[5]
    labels = schedule(seed, k)[3:23]
    out.update(
        counts=c,
        choices=choices,
        gap=u[10],
        now=q.a.summary(rows[4:5], tuple(routes)),
        active=q.a.summary(rows[5:12], tuple(routes)),
        window=q.a.summary(rows[4:12], tuple(routes)),
    )
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries)
    assert before == replay(ar, coef, models, False, entries) and good == replay(
        clean, coef, models, True, entries
    )
    changes = sum(
        q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
        mixed=evaluate(prob, labels),
        after_first=evaluate(prob[1:], labels[1:]),
        first_id=evaluate(prob[:1], labels[:1]),
        cause=int(labels[0]),
        nll=nll,
    )
    return out


def ranker(samples):
    y = np.array([t for _, t in samples])
    weights = {}
    for key in samples[0][0]:
        z = np.stack([features[key] for features, _ in samples])
        w = z.T @ np.linalg.solve(z @ z.T + 0.25 * np.eye(len(y)), y)
        assert np.max(abs(z.T @ (z @ w - y) + 0.25 * w)) < 1e-8
        weights[key] = w
    return weights, y.tolist()


def train(first, coef, n=8):
    heads, curves = neural(first, coef, n)
    models = {"memory": heads["joint"], "neural": heads["memory"]}
    samples = [
        run(seed, k, kind, inter, coef, flips, models, True)
        for seed, k, kind, inter, flips in services(first + 10000, n)
    ]
    models["coef"], curves["targets"] = ranker(samples)
    return models, curves


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])

    def batch(start):
        return [
            run(seed, k, kind, inter, fit[1], flips, models)
            for seed, k, kind, inter, flips in services(start)
        ]

    dev = batch(first + 80000)
    test = batch(first)
    return {
        "version": a.version(),
        "dev": [z["window"] for z in dev],
        "batches": [test[j : j + 8] for j in range(0, 64, 8)],
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "ranker": {k: w.tolist() for k, w in models["coef"].items()},
        "weights": {k: models[k].tolist() for k in ("memory", "neural")},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
