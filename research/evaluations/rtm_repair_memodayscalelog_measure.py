"""R9330. Time validated loads, amendments and exact count readback."""

import platform
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayscalelog_data as m
from rtm_repair_memodayscalelog_store import Store


def prepare(bank, i):
    n = bank["sizes"][i]
    keys = bank["keys"][-n:]
    actions = bank["actions"][-n:]
    edits = []
    for j, (r, a) in enumerate(zip(bank["rows"][i], bank["addresses"][i], strict=True)):
        v = actions[r, a]
        edits.append((r, a, v if j % 2 else 1 - v))
    return (bank["route"], keys, actions), edits


def run(inputs, edits, incremental):
    wall = np.empty(9, dtype=np.int64)
    cpu = np.empty_like(wall)
    totals = np.empty((9, 2, 32), dtype=np.int64)
    for j in range(9):
        c = process_time_ns()
        t = perf_counter_ns()
        if j == 0:
            store = Store(*inputs, incremental)
        else:
            store.update(*edits[j - 1])
        result = store.totals()
        wall[j] = perf_counter_ns() - t
        cpu[j] = process_time_ns() - c
        totals[j] = result
    return wall, cpu, totals, store.storage()


def measure(bank):
    ready = [prepare(bank, i) for i in range(3)]
    for _ in range(3):
        for data in ready:
            for mode in (False, True):
                run(*data, mode)
    rng = np.random.default_rng(933001)
    order = np.array([rng.permutation(6) for _ in range(32)])
    shape = (32, 3, 2)
    raw = {
        k: np.empty(shape + tail, dtype=np.int64)
        for k, tail in (
            ("wall", (9,)),
            ("cpu", (9,)),
            ("totals", (9, 2, 32)),
            ("bytes", ()),
        )
    }
    for j, ways in enumerate(order):
        for way in ways:
            i, a = divmod(int(way), 2)
            for k, v in zip(raw, run(*ready[i], bool(a)), strict=True):
                raw[k][j, i, a] = v
    return raw | {"order": order}


def main(dest):
    out = dest / m.file(9330, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    raw = measure(m.read(9329))
    m.io.save(
        out,
        {
            "run": 9330,
            "registration": m.REG,
            "sources": [m.PINS[9329]],
            "seed": 933001,
            "arch": platform.machine(),
            "platform": platform.system(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "layout": "Nanoseconds and NumPy payload bytes. Rounds x scales x full/incremental x stages. Preparation of edits and diagnostics outside timing.",
        },
        raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else m.io.ROOT)
