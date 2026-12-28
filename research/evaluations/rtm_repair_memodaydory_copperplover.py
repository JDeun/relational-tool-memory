"""Write past reliability into the query direction while preserving the current read."""

import json

import numpy as np
import rtm_repair_memodaydory_pineknot as a
import torch
from rtm_repair_memodaydory_nightbuntingfinch import score

g, t, m, core, z = a.g, a.t, a.m, a.core, a.z
SEEDS = range(126701001, 126701005)
RATES = (0.04, 0.12, 0.20, 0.28)
EMPTY = np.ones(35) / 35


def start(p):
    return p, t.UNIFORM, EMPTY, np.zeros(3), 0.0


def gains(ctx, first, end, par):
    return t.gained(t.ratios(first, ctx[:3], par), t.ratios(end, ctx[:3], par))


def step(ctx, like, inc, eps, threshold):
    long, _, short, acc, d = ctx
    debt = max(0.0, d - inc[2])
    trace = 0.6 * acc + inc
    rec = t.law.base.initial(like, eps)
    reset = debt > threshold + 1.0e-12
    if reset:
        trace[2] = 0.0
        cur = EMPTY
        debt = 0.0
    else:
        w = rec * short
        cur = w / w.sum()
    return (long, rec, cur, trace, float(debt)), bool(reset)


def train(system, D, rng, rate):
    par, seq = a.world.train(system, D, rng, rate, True)
    net, k = system[3], system[5]
    obs = np.vstack([o for _, _, blocks in seq for _, o, _, _ in blocks])
    x, _ = g.l.extended(rng, obs, 8)
    rows = t.representation(system[0], system[1], x)[2].reshape(-1, 16, 8).mean(1)
    edges = np.cumsum([len(v[2]) for v in seq])
    cut = edges[17]
    center = rows[:cut].mean(0)
    scale = rows[:cut].std(0).clip(min=1.0e-7)
    par.update(center=center.tolist(), unit=scale.tolist())
    best = -np.inf
    for threshold in (0.0, 0.12, 0.6):
        pairs = []
        for old, _, blocks in seq:
            state = start(t.posterior(old, par))
            for _, cue, event, like in blocks:
                gain = gains(state, g.evidence(net, k, event, cue), like, par)
                pairs.append((state[3], gain))
                state, _ = step(state, like, gain, par["eps"], threshold)
        acc, target = map(np.array, zip(*pairs, strict=True))
        for alpha in (1.0, 4.0):
            feat = (rows - center) / scale
            feat[:, :3] += alpha * acc
            design = np.column_stack((np.ones(len(feat)), feat))
            x0 = design[:cut]
            coef = np.linalg.solve(
                x0.T @ x0 + np.diag([0.0] + [8.0] * 8), x0.T @ target[:cut]
            )
            values = np.column_stack((np.zeros(len(feat)), design @ coef)).round(11)
            choice = values.argmax(1)
            logged = np.column_stack((np.zeros(len(feat)), target))
            value = logged[np.arange(cut, len(feat)), choice[cut:]].sum()
            if value > best:
                best = value
                par.update(reset=threshold, alpha=alpha, coef=coef.tolist())
    return par


def read(ctx, par, row, mode, slot=None):
    scale = np.asarray(par["unit"])
    trace = ctx[3]
    if mode == "forget":
        trace = np.zeros(3)
    if mode == "swap":
        trace = trace[[1, 0, 2]]
    delta = np.r_[trace * scale[:3] * par["alpha"], 0.0].reshape(2, 2)
    if mode == "mean":
        row = np.broadcast_to(np.asarray(par["center"]).reshape(4, 2), row.shape)
    y = row.copy()
    if slot is None:
        y[:, :2] += delta
    else:
        s, q = slot
        u = q[:, :2]
        den = u.square().sum(-1, keepdim=True)
        if torch.any(den < 1.0e-14):
            raise ValueError("zero query")
        y[:, :2] = t.w.read(
            s[:, :2]
            + t.w.outer(u / den, torch.as_tensor(np.sqrt(3.0) * delta, dtype=u.dtype)),
            u,
        ).numpy()
    x = (y.reshape(len(y), 8).mean(0) - par["center"]) / scale
    v = np.r_[0.0, np.r_[1.0, x] @ np.asarray(par["coef"])].round(11)
    if mode == "no_long":
        v[1] = -np.inf
    if mode == "no_short":
        v[3] = -np.inf
    idx = 0 if mode == "remove" else int(v.argmax())
    return idx, y


def build(name, system, par, pre, view, ctx, cue, first, row, s, q):
    if name in ("raw", "adapter"):
        return m.build(name, system, par, pre, view, ctx, cue, first, row, s, q)
    idx, y = read(ctx, par, row, name, (s, q) if name == "memory" else None)
    p = (t.UNIFORM, *ctx[:3])[idx]
    if name == "reverse":
        cue = cue * np.array([-1, 1, 1, 1])
    if name == "table":
        tab = m.model.data.task.table(
            None, system[5], np.broadcast_to(p, (len(cue), 35)), cue, par
        )
    else:
        tab = a.live.predict(p[None], system[4], cue, par, True)
    if name == "memory":
        bank = m.basecase.State(pre, view, y)
        bank.install(tab)
    else:
        bank = core.Channel(pre, view, tab)
    return tab, bank


def advance(name, ctx, first, like, par):
    if name in ("raw", "adapter"):
        return m.advance(name, ctx, first, like, par)
    return step(
        ctx,
        like,
        gains(ctx, first, like, par),
        par["eps"],
        np.inf if name == "keep" else par["reset"],
    )[0]


MODES = ("memory", "forget", "swap", "mean", "keep", "no_short")


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    sys, D = a.live.prepare(seed, rng)
    par = train(sys, D, np.random.default_rng(seed + 30000), rate)
    net, _rho, k, wires = sys[3:]
    pre = core.setup(net)
    counts = np.zeros((len(MODES), 9), int)
    info = np.zeros(len(MODES))
    error = np.zeros(2)
    for path in a.paths():
        past, notes, blocks = a.draw(rng, wires, path, rate, False)
        st = start(t.posterior(g.evidence(net, k, past, notes), par))
        stale = st
        records = []
        for dev, obs, ev, x, _, _ in blocks:
            _, _, y, _, s, q = t.representation(sys[0], sys[1], x)
            first = g.evidence(net, k, ev, obs)
            view = core.prepare(pre, ev)
            picks = []
            for mode in MODES:
                state = stale if mode == "keep" else st
                idx, row = read(state, par, y, mode)
                if mode == "memory":
                    ref, real = read(state, par, y, mode, (s, q))
                    assert idx == ref
                    error[0] = max(error[0], abs(row - real).max())
                picks.append(
                    (idx, *build(mode, sys, par, pre, view, state, obs, first, y, s, q))
                )
            rec = z.execute(dev, ev, ev.j)
            like = g.evidence(net, k, rec, obs)
            for j, (idx, _, bank) in enumerate(picks):
                state = stale if MODES[j] == "keep" else st
                inc = gains(state, first, like, par)
                v = m.update(MODES[j], bank, rec)
                counts[j, idx] += 1
                counts[j, 4] += int(idx != picks[0][0])
                counts[j, 5:8] += score(dev, v)[0]
                info[j] += np.r_[0.0, inc][idx]
            stale = advance("keep", stale, first, like, par)
            st, reset = step(
                st, like, gains(st, first, like, par), par["eps"], par["reset"]
            )
            counts[0, 8] += int(reset)
            records = [] if reset else [*records, like]
            check = t.posterior(np.vstack(records), par) if records else EMPTY
            error[1] = max(error[1], abs(st[2] - check).max())
    assert max(error) < 1.0e-10
    return {
        "counts": counts.tolist(),
        "info": info.tolist(),
        "error": error.tolist(),
        "fit": [par["reset"], par["alpha"]],
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
