"""Assemble support text from the precommitted factorial design. No run or label join."""

import sys
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_grid_call import SPECS, draw, sha


def contexts():
    return np.array([sorted(d["initial"] + d["remaining"]) for d in draw()])


def render():
    rows = []
    for spec, ids in zip(SPECS, contexts(), strict=True):
        for x in ids:
            options = [
                f"{spec['name']}, {setting}. Now: {spec['inputs'][x]}."
                for setting in spec["settings"]
            ]
            rows.extend([[q, *options] for q in spec["question"]])
    return np.array(rows).reshape(3, 32, 3)


if __name__ == "__main__":
    file = Path(sys.argv[1]) / "questions.npz"
    with file.open("xb") as f:
        np.savez(f, text=render())
    print(sha(file))
