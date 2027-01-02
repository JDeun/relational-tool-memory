"""R9052. Cost of retaining one learned graph or a complete posterior on local CPU."""

import os
import platform
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaysignreset_data as source
import rtm_repair_memodaysignshift_direct as direct
from rtm_prefix_locks import PINS
from rtm_repair_memodaysignshift_fit import evidence, strength
from rtm_repair_memodaysignshift_policy import decide

REG = "f51ca7feeddeaca1c33db07e47ab2bb0503f7666"
NAMES = ("measure", "score", "verify")
PAIRS = np.triu_indices(8, 1)
ARMS = (0, 4)


def file(n, label):
    if n not in range(9052, 9055) or NAMES[n - 9052] != label:
        raise ValueError("Unexpected name")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaysigncost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9052]), PINS[n])


def design():
    graphs = direct.graphs()
    edges = graphs[:, PAIRS[0], PAIRS[1]].astype(float)
    return edges, np.abs(edges), direct.transition(graphs)


def compress(obs, keys, position):
    t, c = evidence(*(obs[key][position] for key in keys))
    return t[PAIRS].astype(float), c[PAIRS].astype(float)


def prepare(obs):
    rows = []
    for r, j in np.ndindex(4, 48):
        old = compress(obs, ("d", "a", "y"), j)
        now = compress(obs, ("new_d", "new_a", "new_y"), (r, j))
        cases = tuple(obs["test_" + k][r, j] for k in ("d", "a", "y"))
        rows.append((old, now, cases, strength(source.RATES[r])))
    return rows


def likelihood(table, stats, k):
    edges, linked, _ = table
    aligned = edges @ stats[0]
    count = linked @ stats[1]
    log = 0.5 * ((count + aligned) * np.log1p(k) + (count - aligned) * np.log1p(-k))
    return np.exp(log - log.max())


def history(table, old, learned):
    edges, linked, idx = table
    if learned:
        value = edges @ old[0]
        best = value.argmax()
        k = np.clip(value[best] / max(1.0, linked[best] @ old[1]), 0.0, 0.90)
        return np.array([best, k], dtype=np.float64)
    p = likelihood(table, old, strength(source.RATES[0]))
    p /= p.sum()
    return 0.5 * p + 0.25 * p[idx].mean(1) + 0.25 / len(p)


def update(table, state, now, true_k, learned):
    edges, _, idx = table
    if learned:
        best, k = int(state[0]), state[1]
        mass = likelihood(table, now, k)
        weighted = mass * (0.25 / len(edges))
        weighted[best] += 0.5 * mass[best]
        neighbors = idx[best]
        weighted[neighbors] += (0.25 / 16) * mass[neighbors]
    else:
        weighted = likelihood(table, now, true_k) * state
    values = (weighted / weighted.sum()) @ edges
    mat = np.eye(8)
    mat[PAIRS] = values
    mat[PAIRS[1], PAIRS[0]] = values
    return mat


def replay(table, rows, learned):
    p0, t0 = process_time_ns(), perf_counter_ns()
    states = [history(table, old, learned) for old, _, _, _ in rows]
    p1, t1 = process_time_ns(), perf_counter_ns()
    matrices = [
        update(table, s, now, k, learned)
        for s, (_, now, _, k) in zip(states, rows, strict=True)
    ]
    p2, t2 = process_time_ns(), perf_counter_ns()
    choices = [
        decide(m[None], *cases)[0]
        for m, (_, _, cases, _) in zip(matrices, rows, strict=True)
    ]
    p3, t3 = process_time_ns(), perf_counter_ns()
    return (
        np.array([[p0, p1, p2, p3], [t0, t1, t2, t3]], dtype=np.int64),
        np.stack(matrices).reshape(4, 48, 8, 8),
        np.stack(choices).reshape(4, 48, 2, 128, 8),
        states[0].nbytes,
    )


def measure():
    if any(
        os.getenv(k) != "1"
        for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")
    ):
        raise ValueError("Require a single numeric thread")
    table = design()
    rows = prepare(source.read(9047))
    target = source.read(9049)
    for i in range(2):
        replay(table, rows, i == 0)
    order = np.random.default_rng(905201).permuted(
        np.tile(np.arange(2), (9, 1)), axis=1
    )
    ticks = np.empty((9, 2, 2, 4), dtype=np.int64)
    diff = np.zeros((9, 2))
    flips = np.zeros((9, 2), dtype=np.int64)
    storage = np.zeros((9, 2), dtype=np.int64)
    for j, pair in enumerate(order):
        for arm in pair:
            stamps, matrix, pred, nbytes = replay(table, rows, arm == 0)
            ticks[j, arm] = stamps
            diff[j, arm] = np.max(np.abs(matrix - target["matrix"][:, :, ARMS[arm]]))
            flips[j, arm] = np.count_nonzero(pred != target["pred"][:, :, ARMS[arm]])
            storage[j, arm] = nbytes
    return {
        "run": 9052,
        "registration": REG,
        "sources": [PINS[n] for n in (9047, 9049)],
        "seed": 905201,
        "system": platform.system(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "layout": "Nine randomized pairs. CPU and wall counters in ns surrounding old compression, recent updates, decision on 128 pairs for each of 192 cases. Per-history storage excludes current observations and transient arrays.",
    }, {
        "ticks": ticks,
        "order": order,
        "diff": diff,
        "flips": flips,
        "bytes": storage,
        "common": np.array([x.nbytes for x in table]),
    }


if __name__ == "__main__":
    io.save(file(9052, "measure"), *measure())
