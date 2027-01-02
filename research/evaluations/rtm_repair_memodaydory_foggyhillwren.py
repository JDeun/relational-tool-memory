"""Use empirical downstream request utility instead of mode certainty."""

import json

import numpy as np
import rtm_repair_memodaydory_winterivytern as w
import torch
from rtm_repair_memodaydory_winterivytern import a, d, f, g, m, z

SEEDS = range(254501001, 254501005)
ARMS = w.ARMS + ("power", "powerfull")
GRID = np.linspace(0.0, 1.0, 65)


def table(samples, counts):
    tab = np.zeros((2, 2, len(GRID)))
    cases = np.zeros((2, 2), int)
    for idx, trace in enumerate(samples):
        clean = (idx // 2) % 2
        for board, s, _, _, _, pool, _, x in trace:
            flag = board.flag
            masks = (1, 1, 1 - clean)
            tabs = g.menu(z.law(counts[flag]), board, s.scout.cell, int(x[2]), masks)
            components = tabs.transpose(2, 0, 1, 3)
            lo = components[0] @ pool[:4]
            hi = components[1] @ pool[4:]
            mass = lo + GRID[:, None, None, None] * (hi - lo)
            scores = mass.max(-1).sum(-1).max(-1)
            assert np.all(np.diff(scores, n=2) >= -1e-12)
            tab[flag, clean] += scores
            cases[flag, clean] += 1
    assert (cases == 192).all()
    return tab / cases[:, :, None]


def future(state, net, rule, signs, tab, bit, curve):
    p = w.prior(state, net, rule)
    total = 0.0
    for mat in tab:
        ev = mat.sum(1)
        s = w.advance(state, net, rule, ev, [*signs, bit])
        q = w.prior(s, net, rule)[1]
        total += (p @ ev) * np.interp(q, GRID, curve)
    return total


def select(curve, log, state, net, rule, signs, tabs, bits, pool):
    immediate = g.value(tabs, w.prior(state, net, rule), pool)
    bonus = np.zeros(3)
    if len(signs) < 23:
        bonus = np.array(
            [
                future(state, net, rule, signs, tab, bit, curve)
                for tab, bit in zip(tabs, bits, strict=True)
            ]
        )
    j = f.rank(immediate + bonus)
    log.append(int(immediate[j] < immediate.max() - f.EPS))
    return j


def plan(seed, k, counts, net, rule, curves):
    # Use the public risk and option type on the board. No switch or delay labels.
    state = w.t.start() if rule == "full" else w.start()
    log = []
    rows = []
    signs = []
    for event in g.release(seed, 4, k):
        board, _, _, _, mask = event
        curve = curves[board.flag, 1 - mask[2]]
        row = g.pull(
            z.law(counts[board.flag]),
            event,
            lambda *args, state=state, curve=curve: select(
                curve, log, state, net, rule, signs, *args
            ),
        )
        rows.append(row)
        signs.append(row[6])
        state = w.advance(state, net, rule, row[3].sum(1), signs)
    assert len(log) == 24 and log[-1] == 0
    return rows, log


def validate(seed, k, counts, net, linear, curves):
    sessions = []
    for theta, rule, name in (
        (net, "normal", "memory"),
        (net, "full", "analytic"),
        (linear, "sum", "sumown"),
    ):
        trace, log = plan(seed, k, counts, theta, rule, curves)
        records = w.reader(trace, net, linear, name)
        for (_, _, diag), loss in zip(records, log, strict=True):
            diag["trade" + name] = loss
        sessions.append(records)
    sessions.append(g.reader(g.policy(seed, 4, k, counts, 0), "first"))
    fast = w.collect(seed, 4, k, counts, net, "normal")
    estimates = d.predict(w.h.encode(fast), net, "normal")
    sessions.append(
        [(row, {"power": hyp[0]}, {}) for row, hyp in zip(fast, estimates, strict=True)]
    )
    sessions.append(g.reader(w.collect(seed, 4, k, counts, net, "full"), "powerfull"))
    return g.compare(sessions, ARMS, "analytic", seed, k)


def fit(seed):
    counts = m.train(seed, z.Clock)
    samples = w.training(seed, counts)
    return (
        counts,
        d.train(samples, False),
        d.train(samples, True),
        table(samples, counts),
    )


def batch(seed):
    params = fit(seed)
    return [validate(seed, k, *params) for k in range(8)]


def study(seeds):
    torch.set_num_threads(1)
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
