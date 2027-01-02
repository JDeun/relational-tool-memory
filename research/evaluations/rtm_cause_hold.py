"""R919. Use the current check immediately and defer its effects on the next four requests."""

import argparse
from copy import deepcopy
from pathlib import Path

import rtm_cause_withdraw as single
import torch

NAMES = ("conflict", "agree", "all")


def suspended(i, history):
    recent = {j: v for j, v in history.items() if 0 < i - j <= 4}
    return {
        name: tuple(
            j
            for j, conflict in recent.items()
            if name == "all" or conflict == (name == "conflict")
        )
        for name in NAMES
    }


def group(weights, s, records, h, a, t, steps, early, baseline):
    state, inputs, ledger = single.initialize(weights, s, records, h, a, t, steps)
    before, history = {}, {}
    results = {k: [] for k in NAMES}
    error = 0.0
    for i, row in enumerate(inputs[2]):
        before.pop(i - 5, None)
        if i in ledger:
            before[i] = deepcopy(state)
        ref = single.advance(state, row, ledger.get(i))
        error = max(error, abs(ref - baseline[i]))
        cache = {(): ref}
        for k, hidden in suspended(i, history).items():
            if hidden not in cache:
                start = min(hidden)
                local = deepcopy(before[start])
                for j in range(start, i + 1):
                    pred = single.advance(
                        local, inputs[2][j], None if j in hidden else ledger.get(j)
                    )
                cache[hidden] = pred
            results[k].append(
                [cache[hidden], len(hidden), i - min(hidden) + 1 if hidden else 0]
            )
        if i in ledger:
            history[i] = row[3] != ledger[i]
    assert len(history) == 8 and error <= 1e-10
    return results, error


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    single.build(parser.parse_args().folder, version=919, runner=group)
