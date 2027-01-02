"""Blind reversible component screening with a readout challenge."""

import json
from itertools import combinations

import numpy as np
import rtm_repair_memodaydory_greyswallow as g

SEEDS = range(51401001, 51401033)
CASES = ("absent", "single", "split", "duplicate", "joint", "sealed", "partial")
PANEL = tuple(combinations(range(6), 1)) + tuple(combinations(range(6), 2))


def effect(case, roles, pilot=False):
    if 2 in roles:
        return 0
    if pilot:
        return 7
    if case == "absent":
        return 0
    if case == "sealed":
        return 7
    if case == "joint":
        return 0 if 0 in roles else (6 | 3)
    if case in ("single", "partial"):
        return 0 if 0 in roles else (5 if case == "partial" else 7)
    a, b = (6, 3) if case == "split" else (7, 7)
    return (0 if 0 in roles else a) | (0 if 1 in roles else b)


def fixture(rng, case, wires):
    def read(ports=(), pilot=False):
        roles = {wires[i] for i in ports}
        polarity = int(3 in roles)
        signal = effect(case, roles, pilot)
        bits = np.array([signal & 1, (signal >> 1) & 1, signal >> 2, 0]) ^ polarity
        obs = (rng.random((40, 4)) < 0.125).astype(int) ^ bits
        return (obs[:, :3] ^ obs[:, 3:]) @ np.array([1, 2, 4])

    return read


def find(read, n, control):
    calls = 0

    def ask(*args):
        nonlocal calls
        calls += 1
        v = np.log(g.VALUES[read(*args)]).sum(0)
        ordered = np.sort(v)
        return int(v.argmax()) if ordered[-1] - ordered[-2] >= np.log(28000) else -1

    base = ask()
    if base <= 0:
        return base, (), calls
    zeros = [a for a in PANEL if len(a) <= n and ask(a) == 0]
    for a in zeros[:8]:
        if control and ask(a, True) != 7:
            continue
        before = ask()
        down = ask(a)
        back = ask()
        if before == base == back and down == 0:
            assert calls <= 36
            return base, a, calls
        break
    assert calls <= 36
    return base, (), calls


def grade(case, wires, result):
    base, a, calls = result
    needed = {"split": 2, "duplicate": 2, "single": 1, "partial": 1, "joint": 1}.get(
        case
    )
    roles = {wires[i] for i in a}
    ok = (
        bool(a)
        and len(a) == needed
        and 2 not in roles
        and effect(case, roles) == 0
        and base == effect(case, set())
    )
    return np.array([int(ok), int(bool(a) and not ok), int(not a), calls * 40])


def trial(seed):
    rng = np.random.default_rng(seed)
    result = {}
    for case in CASES:
        rows = []
        for _ in range(32):
            wiring = rng.permutation(6)
            rows.append(
                [
                    grade(case, wiring, find(fixture(rng, case, wiring), n, pilot))
                    for n, pilot in ((2, False), (1, True), (2, True))
                ]
            )
        result[case] = np.sum(rows, 0).tolist()
    return result


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
