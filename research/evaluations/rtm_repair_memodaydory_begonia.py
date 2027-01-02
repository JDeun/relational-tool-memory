"""BEGONIA. Commit profile decisions for each continuous query before grading."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_heather as h


def freeze(fits, contexts):
    codes = {}
    initial = {}
    guesses = {}
    for name, rows in fits.items():
        codes[name] = {}
        initial[name] = {}
        guesses[name] = [r["source"] for r in rows]
        for method in ("mix", "map", "high", "direct"):
            if method not in rows[0]:
                continue
            outputs = [h.predict(row[method], contexts) for row in rows]
            codes[name][method], initial[name][method] = zip(*outputs, strict=True)
    return {"predictions": codes, "stops": initial, "guesses": guesses}


if __name__ == "__main__":
    fits, features = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    print(
        json.dumps(
            freeze(fits, features["contexts"]),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
