"""STRAKE. Disjoint training before evaluating feasible marginal bounds."""

import json

import rtm_repair_memodaydory_scantling as fit
import torch

SEEDS = range(1543101, 1543105)


def report():
    if not set(SEEDS).isdisjoint((*fit.SEEDS, *range(1542101, 1542105))):
        raise ArithmeticError("Overlap with earlier model")
    return {s: fit.trial(s) for s in SEEDS}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
