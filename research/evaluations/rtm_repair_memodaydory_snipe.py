"""SNIPE. Retrain teacher-distilled controllers without prior weights."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_robin as r

SEEDS = (1755201, 1755202, 1755203)


def train(d, s):
    if d["seed"] != d["teacher"]["seed"]:
        raise ValueError("different installation")
    return r.train(d["teacher"], s)


if __name__ == "__main__":
    r.a.t.setup()
    sources = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            [train(d, s) for d, s in zip(sources, SEEDS, strict=True)],
            allow_nan=False,
            sort_keys=True,
        )
    )
