"""R9103. Measure sequential decisions over recorded responses without SQL or Qwen."""

from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydoublecheck_data as base
from rtm_prefix_locks import PINS
from rtm_repair_memodaydoublecheck_fit import solve
from rtm_repair_memodaydoublecheck_policy import index, inspect

REG = "c6367b4034e6e1eae717fd4dc1e324088c645f94"
NAMES = ("measure", "score", "verify")


def file(n, label):
    if n not in range(9103, 9106) or label != NAMES[n - 9103]:
        raise ValueError("Bad result name")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycheckcost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9103]), PINS[n])


def schedule():
    return np.random.default_rng(910301).permuted(np.tile(np.arange(4), (9, 1)), axis=1)


def execute(past, table, arm, rows):
    result = []
    for groups, replies in rows:
        it = iter(replies)
        result.append(
            inspect(past, groups, table, lambda _i, stream=it: next(stream), arm)
        )
    return result


def measure():
    obs, plan, pol = [base.read(n) for n in (9092, 9093, 9094)]
    w0, c0 = perf_counter_ns(), process_time_ns()
    solved = solve()
    table = index(solved)
    init = np.array([perf_counter_ns() - w0, process_time_ns() - c0])
    for k in solved:
        np.testing.assert_array_equal(solved[k], plan[k])
    order = schedule()
    ticks = np.empty((9, 4, 2, 2), dtype=np.int64)
    verified = np.zeros((9, 4), int)
    rows = []
    for a in range(4):
        rows.append(
            [
                (obs["groups"][w], pol["queries"][w, h, t, a, :, 1].tolist())
                for w, h, t in np.ndindex(256, 3, 2)
            ]
        )
        execute(obs["past"], table, a, rows[a])
    for j, perm in enumerate(order):
        for arm in perm:
            a = int(arm)
            w0, c0 = perf_counter_ns(), process_time_ns()
            raw = execute(obs["past"], table, a, rows[a])
            c1, w1 = process_time_ns(), perf_counter_ns()
            ticks[j, a] = [[w0, w1], [c0, c1]]
            decisions, queries = map(np.stack, zip(*raw, strict=True))
            np.testing.assert_array_equal(
                decisions, pol["decision"][:, :, :, a].reshape(-1, 64)
            )
            np.testing.assert_array_equal(
                queries, pol["queries"][:, :, :, a].reshape(-1, 8, 2)
            )
            verified[j, a] = len(raw)
            del raw
    return {"ticks": ticks, "verified": verified, "initial": init, "order": order}


if __name__ == "__main__":
    io.save(
        file(9103, "measure"),
        {
            "run": 9103,
            "registration": REG,
            "sources": [PINS[n] for n in range(9092, 9095)],
            "arms": base.ARMS[:4],
            "seed": 910301,
            "layout": "Start/end nanoseconds, wall then CPU, 1536 episodes per method. Checks outside measured span. First creation of the decision table timed separately.",
        },
        measure(),
    )
