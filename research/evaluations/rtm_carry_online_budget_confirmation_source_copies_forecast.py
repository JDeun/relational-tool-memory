"""R5751. Collect only observations and lock duplicate-source forecasts."""

import argparse
from itertools import product
from random import Random

import numpy as np
import rtm_carry_online_budget_confirmation_source_copies_memory as memory
import rtm_carry_online_budget_confirmation_source_scope_tools as tools
import torch

score = memory.scope_run.score
DEST = score.path(5751, "copies_predictions")
REG = "c6e5128467bbad31f92afd548623d652d25c616e"
KEYS = ("run", "registration", "weights", "arms", "copies")
N = 4096


def schedule():
    cases = list(product(range(64), range(4), range(2), range(8)))
    Random("rtm/5751/probes/independent").shuffle(cases)
    return cases


def observe(i, bits, s, axis, reported):
    history, probes, _ = tools.descriptors(s, axis)
    old = [
        tools._execute(d, bits, 0, f"history-{i}-{j}") for j, d in enumerate(history)
    ]
    o = (bits >> (4 + axis)) & 1
    new = [
        tools._execute(d, bits, o ^ ((reported >> j) & 1), f"probe-{i}-{j}")
        for j, d in enumerate(probes)
    ]
    return old + new


def inputs():
    settings = schedule()
    rows = [observe(i, *case) for i, case in enumerate(settings)]
    return np.array([case[1:3] for case in settings]), np.array(rows)


def report(fresh):
    torch.set_num_threads(1)
    raw = DEST.with_suffix(".npz")
    if fresh:
        if raw.exists() or DEST.exists():
            raise FileExistsError("Use archived inputs")
        layout, answers = inputs()
    else:
        score.verify_pair(DEST)
        with np.load(raw) as frozen:
            layout, answers = frozen["layout"], frozen["answers"]
    if answers.shape != (N, 12):
        raise ValueError("Incomplete observations")
    forecasts = memory.evaluate(layout, answers)
    return {
        "run": 5751,
        "registration": REG,
        "weights": memory.scope_run.LOCK,
        "arms": memory.ARMS,
        "copies": memory.COPIES,
        "executions": answers.size,
        "count": len(answers),
        "axes": {
            "answers": "episode, nine old followed by S P C",
            "layout": "episode, S and axis",
            "predictions": "episode, copies, arm, goal",
            "restoreError": "maximum state and probability error at three copies",
            "corruptedShift": "maximum prediction shift due to the incorrect source at three copies",
        },
    }, {"ids": np.arange(N), "layout": layout, "answers": answers, **forecasts}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire", action="store_true")
    score.source.store_results(*report(parser.parse_args().acquire), DEST, KEYS)
