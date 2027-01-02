"""Learn check utility with train-only scaling and shared policy observations."""

import json

import numpy as np
import rtm_repair_memodaydory_cloudwoodpiper as b
import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_fernlaketern as d
import rtm_repair_memodaydory_smallwoodhawk as c

SEEDS = range(332701001, 332701009)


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
        actions = dict(actions)
        for reader in ("calculator", "memory"):
            features = np.asarray(select.features[reader])
            actions["plain_" + reader] = r.q.rank(
                features[:, 0] + d.design(features) @ models["policy_" + reader]
            )
        for key, action in actions.items():
            bit = service.verify.ask(key, cells[action])
            ev, tab = menus[action][bit]
            observed = (*row[:3], ev, *row[4:])
            checks[key] = (bit, (observed, mask, (ev, known, tab)))
        assert set(actions) == service.verify.used
        details = (t, actions, forecasts, values, float(mass))
    assert len(baseline) == 20
    select.frozen = checks, details
    return pattern, ar, logs, p, baseline, checks, details


def scale_fit(F, actions, y, keep):
    centered = F - F.mean(1, keepdims=True)
    if not keep.any():
        return np.zeros(7), np.ones(7)
    stats = np.sqrt(np.mean(np.square(centered[keep]), (0, 1)))
    scale = np.maximum(0.02, stats) * np.sqrt(keep.sum())
    x = centered[np.arange(len(F)), actions] / scale
    return d.solve(x, y, keep) / scale, scale


def fit(rows):
    p, info = d.fit(rows)
    group = np.array([v[0] for v in rows])
    actions = np.array([v[1] for v in rows])
    for key in r.READERS:
        features = np.array([v[2][key] for v in rows])
        target = np.array([v[3][key] for v in rows])
        for parity in (0, 1):
            keep = group % 2 != parity
            w, s = scale_fit(features, actions, target, keep)
            corrupted = features.copy()
            corrupted[~keep] += np.arange(3)[:, None]
            bad = target.copy()
            bad[~keep] = 100.0 - bad[~keep]
            other, norm = scale_fit(corrupted, actions, bad, keep)
            assert np.array_equal(other, w) and np.array_equal(norm, s)
        w, s = scale_fit(features, actions, target, np.ones(len(rows), bool))
        info["arms"][key]["scale"] = s.tolist()
        p["scaled_" + key] = w
    return p, info


def teach(models, first, coef, n):
    raw = [
        d.collect(
            first + i,
            i,
            k,
            coef,
            models,
            r.model.damage(first + i, k, r.model.variant(first, k, i)),
        )
        for i in range(n)
        for k in range(8)
    ]
    params, info = fit([z for z in raw if z is not None])
    models.update(params)
    return info


def train(first, coef, n=8):
    models, curves = r.r.train(first, coef, n)
    curves["learner"] = teach(models, first + 30000, coef, n)
    return models, curves


class Scaled(c.Selector):
    def __init__(self, models):
        super().__init__()
        self.models = models

    def pick(self, key, f):
        tag = "memory" if key == "zero" else key
        return r.q.rank(f[:, 0] + d.design(f) @ self.models["scaled_" + tag])

    def contrast(self, ar, p, models, base, seq, t, control):
        checks, details = self.frozen
        for selector in ("plain_calculator", "plain_memory"):
            stream = list(base)
            if t >= 0:
                stream[t] = checks[selector][1]
            bank = r.readers(ar, p, models, False)
            for j, obs in enumerate(stream):
                for k in ("memory", "calculator", "newcalc", "disable"):
                    pred = bank[k].see(*obs)
                    if (
                        t < 0
                        or j < t
                        or details[1][selector] == details[1]["calculator"]
                    ):
                        assert np.array_equal(seq[j][3][k], pred)
                    seq[j][3][selector + "_" + k] = pred
        return (
            {"features": {k: self.features[k] for k in ("calculator", "memory")}}
            if t >= 0
            else {}
        )


def run(*args, **kw):
    agent = Scaled(args[6])
    return b.run(
        *args, select=agent, acquire=observations, observer=agent.contrast, **kw
    )


def study(seeds):
    return r.model.study(
        seeds,
        train=train,
        run=run,
        paths_fn=lambda: b.PATHS,
        cls=r.r.State,
        execute=r.r.forward,
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
