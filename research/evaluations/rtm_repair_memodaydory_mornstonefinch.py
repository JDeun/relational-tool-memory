"""Disambiguation controls using direct lag-mode interactions and nonlinear posteriors."""

import json

import numpy as np
from rtm_repair_memodaydory_frostbaychat import (
    Adjust,
    Exact,
    Mix,
    a,
    classify,
    damage,
    decide,
    evaluate,
    initial,
    m,
    moments,
    prepare,
    q,
    replay,
    schedule,
    score,
    transfer,
    transition,
    variant,
    votes,
    x,
)
from rtm_repair_memodaydory_frostbaychat import (
    train as channels,
)
from rtm_repair_memodaydory_riverfirtern import cell, posterior
from rtm_repair_memodaydory_riverfirtern import train as neural
from rtm_repair_memodaydory_willowcoastrobin import (
    Endpoint,
    ReadOnly,
    clock,
    draw,
    edges,
    g,
    query,
    rate,
)

SEEDS = range(317301001, 317301009)
POLICIES = (
    "memory",
    "interact",
    "directmlp",
    "nostore",
    "posterior",
    "wins",
    "forecast",
    "lex",
    "random",
    "repeat",
)


def release(seed, k, pattern, interrupt, truth, shared, pattern_ids, replica):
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
        if n == 12:
            flip = a.stream(seed, 145 + replica, k)
        if flip.random() < (0.5 if interrupt and gap <= n + 1 < gap + 9 else prob):
            mode ^= 1


def represent(ref, b, hidden, flag):
    p = ref.p.sum((1, 2, 3))
    delayed = p[3:6] - p[6:]
    common = np.r_[1.0, float(flag), b.last[-1], delayed]

    def state(h):
        y = h * p[:, None]
        return np.r_[y.sum(0), y[3:6].sum(0) - y[6:].sum(0)]

    mode = ref.p[..., 1].sum((1, 2)) - ref.p[..., 0].sum((1, 2))
    marginal = mode.sum()
    assoc = (mode - p * marginal) * marginal
    lag = assoc[3:6] - assoc[6:]
    inter = np.r_[common, p[:3], p[3:5] + p[6:8], lag]
    vector = np.r_[p, assoc]
    matrix = np.sin(1.7 * np.outer(np.arange(1, 19), np.arange(1, 9)))
    nonlinear = np.r_[common, np.tanh(4 * vector @ matrix)]
    return {
        "interact": inter,
        "directmlp": nonlinear,
        "memory": np.r_[common, state(hidden[0])],
        "nostore": np.r_[common, state(hidden[1])],
        "posterior": np.r_[common, p[:8]],
    }


def utility(features, coef, bits):
    return {
        name: float(
            (bits[1] - bits[0]) * features["memory" if name == "wins" else name] @ v
        )
        for name, v in coef.items()
    }


def policy(features, coefs, bits):
    delta = utility(features, coefs, bits)
    rev = utility(features, coefs, bits[::-1])
    same = utility(features, coefs, (bits[0], bits[0]))
    assert all(delta[k] == -rev[k] and same[k] == 0 for k in delta)
    return {name: int(v > 1e-12) for name, v in delta.items()}, delta


def collect(seed, k, kind, interrupt, coef, flips, models, replica, request, fit):
    events = release(
        seed, k, kind, interrupt, x.truth(seed, k), seed, schedule(seed, k), replica
    )
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    full = not fit and replica == 0
    b = Mix(p, ar, models["memory"], "memory")
    ref = Exact(p, ar, models["memory"])
    bank = {}
    if full:
        bank["adjust"] = Adjust(p, ar, models["adjust"], "adjust")
        bank["erase"] = Mix(p, ar, models["memory"], "erase")
    hidden = np.zeros((2, 9, 4))
    fixed = moments(p)
    choices = {}
    delta = {}
    before = None
    entries = []
    error = nll = 0.0
    prob = []
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, dup = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        if t == 8:
            if dup and i == 0:
                bits = event[3][:2]
                assert bits[0] != bits[1] and np.array_equal(pred[0], pred[1])
                features = represent(ref, b, hidden, k % 2)
                before = (
                    tuple(bits),
                    features,
                    b.v.tobytes(),
                    hidden.tobytes(),
                    tuple(b.last),
                )
                if request is None:
                    if fit:
                        i = 0
                    else:
                        choices, delta = policy(features, models["coefs"], bits)
                        coin = a.stream(seed, 144, k).integers(2, size=20)
                        other, gap = decide(
                            b, ref, event, masks, pre, models, coin[t], k % 2
                        )
                        choices.update(
                            forecast=other["memory"],
                            lex=0,
                            repeat=other["repeat"],
                            random=other["random"],
                        )
                        delta["forecast"] = gap["memory"]
                        i = choices["memory"]
                else:
                    i = request
            elif fit:
                return None
            elif request is not None:
                raise AssertionError("changed prefix")
        if 9 <= t < 12:
            i = 0
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        y = b.see(row, mask, pack)
        f, check, *_ = posterior(ref, row, mask, pack)
        if t < 8:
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
        )
        assert error < 1e-10 and q.rank(y) == q.rank(check)
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, answers, b.snap(y)))
        if not full and t == 11:
            break
    return ar, logs, entries, error, prob, choices, nll, delta, before


def experiment(seed, k, kind, interrupt, coef, flips, models, fit=False):
    def path(replica, choice):
        return collect(
            seed, k, kind, interrupt, coef, flips, models, replica, choice, fit
        )

    main = path(0, None)
    if main is None:
        return None
    ar, _, entries, error, prob, choices, nll, delta, before = main
    best = choices.get("memory", 0)
    if before is not None:
        pairs = [
            [main if r == 0 and i == best else path(r, i) for i in range(2)]
            for r in range(3)
        ]
        for pair in pairs:
            for trial in pair:
                snap = trial[8]
                assert snap[0] == before[0] and snap[2:] == before[2:]
                assert all(np.array_equal(snap[1][k], before[1][k]) for k in before[1])
                assert all(
                    u[4] == v[4] for u, v in zip(entries[:8], trial[2][:8], strict=True)
                )
                assert all(e[0][2] == 0 for e in trial[2][9:12])
                error = max(error, trial[3])
        labels = schedule(seed, k)[3:23]
        costs = np.array(
            [
                [evaluate(t[4][9:12], labels[9:12])["brier"] / 3 for t in pair]
                for pair in pairs
            ]
        )
        if fit:
            diff = costs[:, 0] - costs[:, 1]
            return (
                before[0],
                before[1],
                float(diff.mean()),
                float(np.where(abs(diff) > 1e-12, np.sign(diff), 0).mean()),
            )
        paths = [main, pairs[0][1 - best]]
    else:
        paths = [main]
        costs = np.zeros((3, 2))
    routes = {key: (0, key) for key in entries[0][3]}
    for name in POLICIES[1:]:
        routes[name] = (choices.get(name, 0) ^ best, "memory")
    out, rows = score([(t[1], t[2]) for t in paths], routes)
    labels = schedule(seed, k)[3:23]
    ids = {
        key: evaluate(paths[idx][4][9:12], labels[9:12])
        for key, (idx, _) in routes.items()
        if key in POLICIES
    }
    if not choices:
        costs[:] = ids["memory"]["brier"] / 3
    out.update(
        eligible=int(bool(choices)),
        gain=delta,
        choices=choices,
        risks=costs.tolist(),
        active=q.a.summary(rows[9:12], tuple(routes)),
        ident=ids,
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


def paired(first, coef, models, n):
    samples = []
    for i in range(n):
        for k in range(8):
            seed = first + i
            ans = experiment(
                seed,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                coef,
                damage(seed, k, variant(first, k, i)),
                models,
                True,
            )
            if ans is not None:
                samples.append(ans)
    return samples


def train(first, coef, n=8):
    models, curves = channels(first, coef, n)
    heads, trace = neural(first, coef, n)
    assert np.allclose(models["memory"], heads["joint"], atol=1e-10, rtol=0.0)
    models["neural"] = heads["memory"]
    curves["neural"] = trace["memory"]
    train_rows = paired(first + 20000, coef, models, n)
    weights = {}
    curves["rank"] = {}
    for key in ("memory", "nostore", "posterior", "wins", "interact", "directmlp"):
        X = np.array(
            [
                (bits[1] - bits[0]) * obs["memory" if key == "wins" else key]
                for bits, obs, _, _ in train_rows
            ]
        )
        y = np.array([u[3 if key == "wins" else 2] for u in train_rows])
        assert X.shape == (len(train_rows), 14)
        curves["rank"][key] = int(np.linalg.matrix_rank(X))
        weights[key] = np.linalg.solve(X.T @ X + 0.25 * np.eye(14), X.T @ y)
    models["coefs"] = weights
    dev = paired(first + 30000, coef, models, n)
    picks = [policy(obs, weights, bits)[0] for bits, obs, _, _ in dev]
    curves["split"] = [
        len(train_rows),
        len(dev),
        *[
            sum(v[k] != v["memory"] for v in picks)
            for k in ("nostore", "posterior", "wins")
        ],
    ]
    return models, curves


run = experiment


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
                models,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {
            k: w.tolist()
            for k, w in models.items()
            if k not in ("service", "bits", "channels", "signs", "coefs")
        },
        "policy": {k: w.tolist() for k, w in models["coefs"].items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
