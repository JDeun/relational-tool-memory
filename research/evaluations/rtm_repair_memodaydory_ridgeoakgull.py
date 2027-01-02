"""Match direction-only, cell-only and joint control on separate live trajectories."""

import json

import numpy as np
import rtm_repair_memodaydory_foggyhillwren as utility
import rtm_repair_memodaydory_shadeduneauk as c
from rtm_repair_memodaydory_shadeduneauk import a, b, f, g, m, u, z

SEEDS = range(256701001, 256701005)
ARMS = (
    "memory",
    "direct",
    "analytic",
    "same",
    "cross",
    "fast",
    "single",
    "repeat",
    "late",
    "opposite",
    "now",
    "plain",
    "first",
    "direction",
    "cell",
)


def actions(bits, style):
    if style == "first":
        return (0,)
    if style == "direction":
        return (0, 1)
    if style == "cell":
        return (0, 2) if bits[0] == bits[2] else (0,)
    return (0, 1, 2)


def expected(state, small, signs, curve, tabs, bits, pool):
    mode, advance = (b.mode, c.step) if small else (u.mode, u.step)
    p = mode(state)
    scores = g.value(tabs, p, pool)
    if len(signs) < 23:
        for i, (tab, bit) in enumerate(zip(tabs, bits, strict=True)):
            for mat in tab:
                ev = mat.sum(1)
                new = advance(state, ev, [*signs, bit])
                scores[i] += (p @ ev) * np.interp(mode(new)[1], utility.GRID, curve)
    return scores


def choose(state, small, signs, curve, style, tabs, bits, pool):
    options = actions(bits, style)
    if len(options) == 1:
        return options[0]
    values = expected(state, small, signs, curve, tabs, bits, pool)
    return options[f.rank(values[list(options)])]


def collect(seed, k, counts, curves, style, selector=choose):
    small = style == "memory"
    state = c.start() if small else u.start()
    advance = c.step if small else u.step
    rows = []
    signs = []
    for event in u.release(seed, 4, k):
        board, _, _, bits, mask = event
        curve = curves[board.flag, 1 - mask[2]]
        row = g.pull(
            z.law(counts[board.flag]),
            event,
            lambda *args, state=state, curve=curve: selector(
                state, small, signs, curve, style, *args
            ),
        )
        assert row[2] in actions(bits, style)
        signs.append(row[6])
        if len(signs) < 24:
            state = advance(state, row[3].sum(1), signs)
        rows.append(row)
    return rows


def crossed(trace, widths, main):
    base = c.route(trace, widths)
    if main:
        ref = c.route(trace, widths, external=True)
        fault = c.restore(trace, widths, base)
    exact = b.exact(trace)
    records = []
    for n, row in enumerate(trace):
        mat, pool = row[3], row[5]
        full, one, again, _ = exact[n]
        j, stage, cost, _, p, _, _ = base[n]
        now = f.rank(mat.ravel() @ pool)
        if main:
            assert ref[n][:3] == base[n][:3] and abs(p - ref[n][4]) <= 1e-12
            weights = np.array([1 - p, p])
            ids = {
                "memory": j,
                "direct": ref[n][0],
                "same": full,
                "fast": g.pick(mat, weights, pool),
                "single": one,
                "repeat": again,
                "late": b.late(mat, pool, weights),
                "opposite": g.pick(mat, weights[::-1], pool),
                "now": now,
            }
            test = n in (6, 12, 18)
            diag = {
                "revision": int(test),
                "restored": int(test and fault[n][0] != j),
                "steps": cost,
                "backup": int(stage == 3),
                "inverse": min(3, n) if stage else 0,
            }
        else:
            ids = {"analytic": full, "cross": j, "plain": now}
            diag = {"crosssteps": cost}
        records.append((row, ids, diag))
    return records


def restricted(trace, tag):
    actual = b.exact(trace)
    return [
        (row, {tag: value[0]}, {}) for row, value in zip(trace, actual, strict=True)
    ]


def validate(seed, k, counts, curves, widths):
    traces = {
        style: collect(seed, k, counts, curves, style)
        for style in ("memory", "analytic", "first", "direction", "cell")
    }
    sessions = [
        crossed(traces["memory"], widths, True),
        crossed(traces["analytic"], widths, False),
    ]
    for style in ("first", "direction", "cell"):
        sessions.append(restricted(traces[style], style))
    for i, (_, _, diag) in enumerate(sessions[0]):
        first, direction, cell = [
            traces[tag][i] for tag in ("first", "direction", "cell")
        ]
        assert (
            first[0].options[first[2]].cell == direction[0].options[direction[2]].cell
        )
        assert first[6] == cell[6]
        diag.update(
            polarity=int(direction[6] != first[6]), sensor=int(cell[2] != first[2])
        )
    return g.compare(sessions, ARMS, "analytic", seed, k)


def fit(seed):
    counts = m.train(seed, z.Clock)
    train = b.training(seed, counts)
    return counts, utility.table(train, counts), c.calibrate(train)


def batch(seed):
    params = fit(seed)
    return [validate(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
