"""Cross the choice of one live recheck with the reader of its evidence."""

import json
from copy import copy

import numpy as np
import rtm_repair_memodaydory_olivecliffskua as r
from rtm_repair_memodaydory_amberhollowjay import decode
from rtm_repair_memodaydory_hazelpineauk import (
    classify,
    duplicate,
    evaluate,
    initial,
    moments,
    pending,
    prepare,
    q,
    recover,
    schedule,
    score,
    snapshot,
    transfer,
    transition,
    votes,
    x,
)
from rtm_repair_memodaydory_olivecliffskua import a as model
from rtm_repair_memodaydory_riverfirtern import encode
from rtm_repair_memodaydory_willowcoastrobin import (
    Endpoint,
    ReadOnly,
    a,
    clock,
    draw,
    edges,
    g,
    query,
    rate,
)

SEEDS = range(330101001, 330101009)
READERS = ("memory", "disable", "newcalc", "calculator", "adjust")
PICKS = (*READERS, "zero")
ACTORS = (*PICKS, "skip")
PATHS = {
    k: r.routes()[k]
    for k in (*READERS[:-1], "reflect", "output", "reset", "baseonly", "nofeed")
}


class Verification:
    """Only the environment owns the current keys. One fresh call per locked policy."""

    def __init__(self, keys, past, allowed):
        self._keys = keys
        self._past = past
        self.allowed = frozenset(allowed)
        self.used = set()

    def ask(self, which, cell):
        assert which not in self.used and cell in self.allowed
        self.used.add(which)
        req, old = self._past[cell]
        assert (
            req.cell == cell
            and req.seconds == 21600
            and clock.pair(req, 0) == clock.pair(req, 1)
        )
        return decode(req, ReadOnly.run(req, self._keys[cell])) ^ decode(req, old)


def release(seed, k, pattern, interrupt, truth, shared, pattern_ids):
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
        s.verify = Verification(
            keys, past, (b, c, next(i for i in range(6) if i not in (x, y, w, b, c)))
        )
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


def panels(board, scout, masked, old, bit, i, y, original, pool):
    """Joint table conditioned on the scout. No independence approximation."""
    bits = a.BITS
    W = x.law(board.flag) * (bits[:, scout.cell] == bit)
    W = W / W.sum(1, keepdims=True)
    target = sum(
        (bits[:, req.cell] ^ old[req.cell]) << (1 - j)
        for j, req in enumerate(board.final)
    )
    other = board.options[2 if i < 2 else 0].cell
    cell = board.options[i].cell
    forbidden = {scout.cell, *(req.cell for req in board.final)}
    cells = [cell, other, next(iter(set(range(6)) - forbidden - {cell, other}))]
    assert len(set(cells)) == 3 and not forbidden.intersection(cells)
    selected = (bits[None, :, cell] ^ (masked[i] * np.arange(2)[:, None])) == y
    menus = []
    for j in cells:
        joint = np.einsum(
            "gz,mz,ze,za->egma", W, selected, np.eye(2)[bits[:, j]], np.eye(4)[target]
        )
        assert abs(joint.sum(0) - original).max() < 1e-12
        menu = []
        for tab in joint:
            ev = tab.sum(-1)
            ans = np.divide(
                tab @ pool[:4, :4],
                ev[..., None],
                out=np.full_like(tab, 0.25),
                where=ev[..., None] > 0,
            )
            menu.append((ev, ans.reshape(20, 4)))
        menus.append(menu)
    return cells, menus


def speculative(state, mask, ev, tab):
    mass = state.p * np.stack([ev, q.swap(ev, mask)])[None]
    z = float(mass.sum())
    if not z:
        return None
    post = mass / z
    prior = state.p.sum((1, 2, 3))
    F = encode(post, prior, z, tab, mask)
    base = F[2] @ F[3]
    neural = copy(state).read(F)[0] if isinstance(state, r.State) else base
    return z, neural, base, F[2]


def predict(state, mask, menus):
    options = []
    for menu in menus:
        pair = [speculative(state, mask, *v) for v in menu]
        live = [p for p in pair if p is not None]
        total = sum(z for z, *_ in live)
        posterior = sum(z * h for z, _, _, h in live) / total
        confidence = sum(z * v.max() for z, v, _, _ in live) / total
        bayes = sum(z * b.max() for z, _, b, _ in live) / total
        achieved = sum(z * b[q.rank(v)] for z, v, b, _ in live) / total
        assert achieved <= bayes + 1e-12
        info = sum(z * ((h - posterior) ** 2).sum() for z, _, _, h in live) / total
        options.append(
            (pair, posterior, np.array([total, confidence, bayes, achieved, info]))
        )
    assert all(
        abs(h - options[0][1]).max() < 1e-10 and abs(t[0] - options[0][2][0]) < 1e-10
        for _, h, t in options
    )
    return options


def choose(z, key, bank, models):
    return q.rank(z[:, 1])


def decide(bank, mask, menus, models, select):
    states = {k: bank[k] for k in READERS}
    states["zero"] = copy(bank["memory"])
    states["zero"].h = np.zeros_like(states["zero"].h)
    choices, forecasts, utilities = {}, {}, {}
    for k, state in states.items():
        before = state.p.tobytes()
        vals = predict(state, mask, menus)
        z = np.stack([v[-1] for v in vals])
        choice = select(z, k, state, models)
        assert before == state.p.tobytes() and 0 <= choice < 3
        choices[k] = int(choice)
        forecasts[k] = vals[choice]
        utilities[k] = z.tolist()
    return choices, forecasts, utilities


def observations(seed, k, kind, interrupt, coef, flips, models, select, allow):
    pattern = schedule(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    fixed = moments(p)
    bank = model.make_bank(p, ar, models, PATHS, r.State)
    baseline = []
    checks = {}
    details = None
    for t, event in enumerate(events):
        board, scout, service, _bits, masked = event
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        table, _ = votes(fixed, masks, pre)
        i = q.rank(table.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        obs = (row, mask, pack)
        baseline.append(obs)
        _, fixed, _, mass = transition(fixed, *obs)
        y = row[7][1]
        assert abs(mass - table[i, y].sum()) < 1e-10
        if details is not None:
            continue
        if not allow(t, mass):
            for tag in READERS:
                bank[tag].see(*obs)
            continue
        cells, menus = panels(
            board, scout, masked, *pre[:2], i, y, pre[2][:, i, y], pre[4]
        )
        actions, forecasts, values = decide(bank, mask, menus, models, select)
        assert tuple(actions) == PICKS and not service.verify.used
        for key, action in actions.items():
            bit = service.verify.ask(key, cells[action])
            ev, tab = menus[action][bit]
            observed = (*row[:3], ev, *row[4:])
            checks[key] = (bit, (observed, mask, (ev, known, tab)))
        assert set(actions) == service.verify.used
        details = (t, actions, forecasts, values, float(mass))
    assert len(baseline) == 20
    return pattern, ar, logs, p, baseline, checks, details


def surprise(t, mass):
    return t >= 2 and mass < 0.5 - 1e-10


def view(bank, full):
    if full:
        return bank
    return {tag: bank[tag] for tag in READERS}


def readers(ar, p, models, full):
    bank = model.make_bank(p, ar, models, PATHS, r.State)
    bank["calibrated"] = model.Adjust(p, ar, models["calibrated"], "adjust")
    return view(bank, full)


def play(ar, p, models, stream, full):
    bank = readers(ar, p, models, full)
    seq = []
    controls = []
    for obs in stream:
        pred = {tag: s.see(*obs) for tag, s in bank.items()}
        s = bank["memory"]
        seq.append((*obs, pred, snapshot(s, pred["memory"], s.h)))
        controls.append((float(s.gain), s.belief.copy()))
    return seq, controls


def cross(p, ar, models, baseline, checks, details):
    t, actions, forecasts, values, prob = details or (
        -1,
        {k: -1 for k in PICKS},
        {},
        {},
        None,
    )
    paths = {}
    trace = {}
    for key in ACTORS:
        act = actions.get(key, -1)
        if act not in paths:
            obs = list(baseline)
            if act != -1:
                obs[t] = checks[key][1]
            paths[act] = play(ar, p, models, obs, key == "memory")
        seq, ctl = paths[act]
        if t >= 0 and key not in ("zero", "skip"):
            bit = checks[key][0]
            trial = forecasts[key][0][bit]
            assert abs(trial[1] - seq[t][3][key]).max() < 1e-10
            assert (
                abs(
                    sum(v[0] for v in forecasts[key][0] if v is not None)
                    - values[key][0][0]
                )
                < 1e-10
            )
        trace[key] = (seq, ctl)
    ref, _control = trace["memory"]
    audit = {
        "t": t,
        "choice": actions,
        "expected": values,
        "base_mass": prob,
        "unique": len(paths) - 1,
    }
    if t >= 0:
        base = forecasts["memory"][1]
        z, _, _, h = forecasts["memory"][0][checks["memory"][0]]
        likelihood = np.divide(
            h * (z / values["memory"][0][0]),
            base,
            out=np.zeros_like(base),
            where=base > 0,
        )
        assert min(likelihood) >= 0 and max(likelihood) < 1 + 1e-10
        audit.update(
            prior=base.tolist(),
            post=h.tolist(),
            likelihood=likelihood.tolist(),
            old=q.rank(base),
            new=q.rank(h),
            gain=[trace[key][1][t][0] for key in ("skip", "memory")],
        )
    for j, entry in enumerate(ref):
        pred = entry[3]
        for key in (*READERS[1:], "zero", "skip"):
            other = trace[key][0][j][3]
            pred["via_" + key] = other["memory"]
            if key in READERS:
                pred["own_" + key] = other[key]
        if j < t or t < 0:
            assert all(
                np.array_equal(pred["memory"], pred["via_" + k])
                for k in (*READERS[1:], "zero", "skip")
            )
    return ref, trace, audit


def restoration(ar, flips, coef, models, seq):
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    old = [e[4] for e in seq]
    fixed = recover(clean, coef, models, True, seq, PATHS, r.State)
    assert old == recover(ar, coef, models, False, seq, PATHS, r.State)
    assert fixed == recover(clean, coef, models, True, seq, PATHS, r.State)
    return sum(
        q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
        for u, v in zip(old, fixed, strict=True)
    )


def run(
    seed,
    k,
    kind,
    interrupt,
    coef,
    flips,
    models,
    select=choose,
    allow=surprise,
    hook=None,
    **kw,
):
    pattern, ar, logs, p, baseline, checks, details = observations(
        seed, k, kind, interrupt, coef, flips, models, select, allow
    )
    seq, trace, audit = cross(p, ar, models, baseline, checks, details)
    revised = restoration(ar, flips, coef, models, seq)
    err = duplicate(p, ar, seq, models, PATHS, r.forward)
    if hook:
        hook(ar, flips, coef, models, seq, audit)
    routes = {k: (0, k) for k in seq[0][3]}
    assert next(iter(routes)) == "memory" and all(set(e[3]) == set(routes) for e in seq)
    out, rows = score([(logs, seq)], routes)
    t = audit["t"]
    when = max(0, t)
    out["at"] = q.a.summary([rows[when]], tuple(routes))
    out["after"] = q.a.summary(rows[when:], tuple(routes))
    out["later"] = q.a.summary(rows[when + 1 :], tuple(routes)) if when < 19 else None
    out.update(
        error=err,
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        revised=revised,
        audit=audit,
    )
    out["causes"] = {
        key: evaluate([z[1] for z in data[1]][1:], pattern[4:23])
        for key, data in trace.items()
    }
    out["_pending"] = pending(p, ar, seq)
    return out


def study(seeds):
    return model.study(
        seeds,
        train=r.train,
        run=run,
        paths_fn=lambda: PATHS,
        cls=r.State,
        execute=r.forward,
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
