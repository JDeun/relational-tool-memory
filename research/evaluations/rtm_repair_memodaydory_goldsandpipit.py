"""Common-random-number timing screen with selection confined to training."""

import json

import numpy as np
from rtm_repair_memodaydory_willowcoastrobin import (
    Endpoint,
    Exact,
    Mix,
    ReadOnly,
    a,
    classify,
    clock,
    damage,
    draw,
    edges,
    evaluate,
    g,
    initial,
    m,
    moments,
    prepare,
    q,
    query,
    rate,
    replay,
    schedule,
    score,
    transfer,
    transition,
    variant,
    votes,
    x,
)
from rtm_repair_memodaydory_willowcoastrobin import (
    train as fitmix,
)

SEEDS = range(318101001, 318101009)


def train(first, coef, n=8):
    return fitmix(first, coef, n)


def release(seed, k, pattern, interrupt, truth, shared, pattern_ids, audit):
    block = 4
    turn, latest = edges(shared, k)
    first = a.stream(seed, 107, k).permutation(6)
    second = np.array([0, 1, 3, 2, 4, 5])[first]
    links = first
    cut = int(a.stream(shared, 126, k).integers(2, 24))
    gap = int(a.stream(shared, 127, k).integers(4, 13))
    rng = a.stream(shared, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    for n in range(24):
        if n == turn and pattern != "stable":
            links = second
        if n == latest and pattern in ("again", "return"):
            links = (
                first if pattern == "return" else np.array([0, 1, 4, 3, 2, 5])[first]
            )
        old, now = draw(rw, k % 2, links)
        past = clock.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = clock.make(left, w, (2018, 2020), a.TRAIN, 0)
        p, q = action.integers(2, size=2).tolist()
        bits = (p, 1 - p, q)
        masked = (1, 1, 1 - (k // 2 % 2))
        options = tuple(
            g.option(right, cell, bit, u)
            for cell, bit, u in zip((b, b, c), bits, masked, strict=True)
        )
        style = int(noon.integers(2))
        final = tuple(query(last, j, style) for j in (x, y))
        keys = [(int(u), mode) for u in now]
        if truth:
            group = np.empty(6, dtype=int)
            group[links] = np.repeat(np.arange(2), 3)
            for index in (0, 2):
                cell = options[index].cell
                flag = int(masked[index] and group[w] == group[cell])
                keys[cell] = (keys[cell][0], mode ^ flag)
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        audit.append(int(mode))
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut:
            orientation ^= 1
        j = pattern_ids[n]
        prob = (
            rate(truth, (1, -1, 0)[j])
            if j < 3
            else (0.42 if n < lag else (0.06, 0.78)[orientation ^ signs[n - lag]])
        )
        if flip.random() < (0.5 if interrupt and gap <= n + 1 < gap + 9 else prob):
            mode ^= 1


def collect(
    seed, k, kind, interrupt, coef, flips, models, turn, horizon, arm, cross, full
):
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
        if full
        else {}
    )
    fixed = moments(p)
    entries = []
    prob = []
    error = nll = 0.0
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, dup = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        if t == turn:
            eligible = bool(cross or (dup and i == 0))
            if eligible:
                if not cross:
                    assert (
                        np.array_equal(pred[0], pred[1]) and event[3][0] != event[3][1]
                    )
                i = arm * (2 if cross else 1)
        elif turn < t <= turn + horizon:
            i = 0
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        y = b.see(row, mask, pack)
        check = ref.see(row, mask, pack)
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
    return ar, logs, entries, error, prob, nll, eligible, audit[4:]


def counts(rows, paths, turn, h, eligible):
    pairs = [(p[2], p[7]) for p in paths]
    (left, a), (right, b) = pairs[0], pairs[-1]
    vals = []
    for t in range(turn + 1, turn + h + 1):
        lft, rgt = left[t], right[t]
        assert lft[0][2] == rgt[0][2] == 0
        hits, _, guess, _ = rows[t]
        u, v = [int(all(hits[key])) for key in ("zero", "other")]
        vals.append(
            [
                1,
                a[t] != b[t],
                lft[0][7][1] != rgt[0][7][1],
                np.max(abs(lft[3]["memory"] - rgt[3]["memory"])) > 1e-10,
                guess["zero"] != guess["other"],
                u,
                v,
                u > v,
                v > u,
            ]
        )
    z = np.sum(vals, 0).astype(int).tolist()
    return z + [max(z[5:7]), int(eligible)]


def run(
    seed,
    k,
    kind,
    interrupt,
    coef,
    flips,
    models,
    turn=8,
    horizon=7,
    cross=False,
    full=True,
):
    def path(arm):
        return collect(
            seed,
            k,
            kind,
            interrupt,
            coef,
            flips,
            models,
            turn,
            horizon,
            arm,
            cross,
            full,
        )

    main = path(0)
    ar, _, entries, error, prob, nll, eligible, _ = main
    paths = [main]
    if eligible:
        alt = path(1)
        paths.append(alt)
        error = max(error, alt[3])
        assert alt[6] and [e[4] for e in entries[:turn]] == [
            e[4] for e in alt[2][:turn]
        ]
        if not cross:
            assert np.array_equal(entries[turn][3]["memory"], alt[2][turn][3]["memory"])
    routes = {key: (0, key) for key in entries[0][3]}
    routes.update(zero=(0, "memory"), other=(int(eligible), "memory"))
    out, rows = score([(t[1], t[2]) for t in paths], routes)
    if not full:
        return [counts(rows, paths, turn, h, eligible) for h in (3, 7)]
    labels = schedule(seed, k)[3:23]
    out.update(
        counts=counts(rows, paths, turn, horizon, eligible),
        active=q.a.summary(rows[turn + 1 : turn + 1 + horizon], tuple(routes)),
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


def gridrow(turn, h, values):
    z = np.sum(values, 0).tolist()
    return {
        "turn": turn,
        "h": h,
        "counts": z,
        "gain": z[9] - max(z[5:7]),
        "raw": values,
    }


def choose(grid):
    return max(
        grid,
        key=lambda r: (
            r["gain"] / r["counts"][0],
            r["counts"][4] / r["counts"][0],
            -r["turn"],
            -r["h"],
        ),
    )


def services(first, n=8):
    for i in range(n):
        for k in range(8):
            yield (
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                damage(first + i, k, variant(first, k, i)),
            )


def screen(first, coef, models, cross=False, n=8):
    grid = []
    for turn in (4, 8, 12):
        pairs = [
            run(seed, k, kind, inter, coef, flips, models, turn, 7, cross, False)
            for seed, k, kind, inter, flips in services(first, n)
        ]
        for h, values in zip((3, 7), zip(*pairs, strict=True), strict=True):
            grid.append(gridrow(turn, h, values))
    return grid


def study(seeds, cross=False):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    grid = screen(first + 70000, fit[1], models, cross)
    winner = choose(grid)
    turn, h = winner["turn"], winner["h"]

    def batch(start):
        return [
            run(seed, k, kind, inter, fit[1], flips, models, turn, h, cross)
            for seed, k, kind, inter, flips in services(start)
        ]

    dev = batch(first + 80000)
    test = batch(first)
    return {
        "version": a.version(),
        "grid": grid,
        "choice": [turn, h],
        "dev": [z["counts"] for z in dev],
        "batches": [test[j : j + 8] for j in range(0, 64, 8)],
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
