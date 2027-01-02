"""Value prospective evidence about wiring and the learned relation axis."""

import json

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r

SEEDS = range(330501001, 330501009)


def direction(state, key, mask, pack):
    ev, _, tab = pack
    mass = state.p * np.stack([ev, r.q.swap(ev, mask)])[None]
    old = state.p.sum((1, 2, 3))
    f, rel, now, _ = r.encode(mass / mass.sum(), old, mass.sum(), tab, mask)
    if key in ("memory", "zero", "disable"):
        h = state.h.ravel()
    elif key == "newcalc":
        w = state.new
        info = np.r_[1.0, f[0, 1], now @ now, abs(f[:, 3]).sum(), f[0, 4:]]
        gain = r.r.sparse(info @ w[88:96] + info[1] - 0.5)
        raw = f @ w[:32].reshape(8, 4)
        d = gain * rel @ w[48:72].reshape(6, 4)
        h = np.tanh((np.tanh(raw + d) - np.tanh(raw)) @ w[80:84])
    else:
        h = now - old
    centered = h - now @ h
    return centered / max(1e-8, abs(centered).max())


def variation(probs, means):
    x, y = means
    return float(probs[0] * probs[1] * np.square(x - y).sum())


def resolution(state, axis, mask, menu):
    masses = []
    parts = []
    for ev, _ in menu:
        m = state.p * np.stack([ev, r.q.swap(ev, mask)])[None]
        z = m.sum()
        masses.append(z)
        h = m / z if z > 0 else np.zeros_like(m)
        parts.append(
            (
                h.sum((0, 1, 3)),
                h.sum((0, 2, 3)),
                h.sum((1, 2, 3)),
                h.sum((1, 2, 3)) @ axis,
            )
        )
    p = masses / np.sum(masses)
    return np.array([variation(p, pair) for pair in zip(*parts, strict=True)])


class Selector:
    def __init__(self):
        self.features = {}

    def context(self, menus, mask, pack):
        self.context_data = menus, mask, pack
        return self

    def __call__(self, z, key, state, models):
        menus, mask, pack = self.context_data
        axis = direction(state, key, mask, pack)
        extra = np.stack([resolution(state, axis, mask, m) for m in menus])
        assert abs(z[:, 4] - extra[:, 2]).max() < 1e-10
        features = np.column_stack([z[:, 1:4], extra])
        self.features[key] = features.tolist()
        return self.pick(key, features)

    def pick(self, key, f):
        return r.q.rank(f[:, 0] + f[:, 3] + 0.5 * f[:, 4] + 0.5 * f[:, 6])


def observations(seed, k, kind, interrupt, coef, flips, models, select, allow):
    pattern = r.schedule(seed, k)
    events = r.release(seed, k, kind, interrupt, r.x.truth(seed, k), seed, pattern)
    ar, logs = r.transfer(events, k % 2, flips)
    p = r.initial(ar, coef)
    fixed = r.moments(p)
    bank = r.model.make_bank(p, ar, models, r.PATHS, r.r.State)
    baseline = []
    checks = {}
    details = None
    for t, event in enumerate(events):
        board, scout, service, _bits, masked = event
        pre = r.prepare(event, r.x.law(k % 2))
        masks = r.q.bits(event)
        table, _ = r.votes(fixed, masks, pre)
        i = r.q.rank(table.max(2).sum(1))
        row, known = r.q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = r.q.v.packet(row, known, pre[2])
        obs = (row, mask, pack)
        baseline.append(obs)
        _, fixed, _, mass = r.transition(fixed, *obs)
        y = row[7][1]
        assert abs(mass - table[i, y].sum()) < 1e-10
        if details is not None:
            continue
        if not allow(t, mass):
            for tag in r.READERS:
                bank[tag].see(*obs)
            continue
        cells, menus = r.panels(
            board, scout, masked, *pre[:2], i, y, pre[2][:, i, y], pre[4]
        )
        actions, forecasts, values = r.decide(
            bank, mask, menus, models, select.context(menus, mask, pack)
        )
        assert tuple(actions) == r.PICKS and not service.verify.used
        for key, action in actions.items():
            bit = service.verify.ask(key, cells[action])
            ev, tab = menus[action][bit]
            observed = (*row[:3], ev, *row[4:])
            checks[key] = (bit, (observed, mask, (ev, known, tab)))
        assert set(actions) == service.verify.used
        details = (t, actions, forecasts, values, float(mass))
    assert len(baseline) == 20
    return pattern, ar, logs, p, baseline, checks, details


def run(
    seed, k, kind, interrupt, coef, flips, models, select=None, allow=r.surprise, **kw
):
    if select is None:
        select = Selector()
    pattern, ar, logs, p, baseline, checks, details = observations(
        seed, k, kind, interrupt, coef, flips, models, select, allow
    )
    seq, trace, audit = r.cross(p, ar, models, baseline, checks, details)
    audit["features"] = select.features
    revised = r.restoration(ar, flips, coef, models, seq)
    err = r.duplicate(p, ar, seq, models, r.PATHS, r.r.forward)
    routes = {k: (0, k) for k in seq[0][3]}
    assert next(iter(routes)) == "memory" and all(set(e[3]) == set(routes) for e in seq)
    out, rows = r.score([(logs, seq)], routes)
    t = audit["t"]
    when = max(0, t)
    out["at"] = r.q.a.summary([rows[when]], tuple(routes))
    out["after"] = r.q.a.summary(rows[when:], tuple(routes))
    out["later"] = r.q.a.summary(rows[when + 1 :], tuple(routes)) if when < 19 else None
    out.update(
        error=err,
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=r.classify(flips),
        revised=revised,
        audit=audit,
    )
    out["causes"] = {
        key: r.evaluate([z[1] for z in data[1]][1:], pattern[4:23])
        for key, data in trace.items()
    }
    out["_pending"] = r.pending(p, ar, seq)
    return out


def study(seeds):
    return r.model.study(
        seeds,
        train=r.r.train,
        run=run,
        paths_fn=lambda: r.PATHS,
        cls=r.r.State,
        execute=r.r.forward,
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
