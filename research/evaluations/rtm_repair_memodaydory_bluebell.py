"""BLUEBELL. Select and commit continuous decisions on both versions of a record."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_begonia as b


def predict(fits, inputs):
    if set(fits) != {"weighted", "same", "uniform", "edited"}:
        raise ValueError("incomplete designs")
    if len(inputs["contexts"]) != 512 or any(len(v) != 216 for v in fits.values()):
        raise ValueError("unexpected dimensions")
    return b.freeze(fits, inputs["contexts"])


if __name__ == "__main__":
    print(
        json.dumps(
            predict(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
