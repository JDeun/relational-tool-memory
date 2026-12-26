"""R6754. Fix the development prompts for relay implementation checks."""

import json

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "247849c6f7e646d32294f91b4bc7209b5a7f0a81"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-relay-{label}.json"


DEST = file(6754, "data")


def prepare(a):
    rows = []
    for i, j in np.ndindex(6, 2):
        indices = np.flatnonzero((a["family"] == i) & (a["language"] == j))
        if len(indices) != 4:
            raise ValueError("Uneven development panel")
        rows.append(indices[0])
    prompts = np.stack([a["current"][rows], a["literal"][rows]], axis=1)
    if prompts.shape != (12, 2, 2) or len(set(prompts.ravel())) != 48:
        raise ValueError("Wrong prompt selection")
    for x, y in prompts.reshape(24, 2):
        p, first, second, end = x.rsplit("\n", 3)
        if (
            not first.startswith("A. ")
            or not second.startswith("B. ")
            or end != "Answer:"
            or y != p + "\nA. " + second[3:] + "\nB. " + first[3:] + "\nAnswer:"
        ):
            raise ValueError("Option exchange")
    return {
        "prompt": prompts.reshape(-1),
        "row": np.asarray(rows),
        "order": np.tile([0, 1], 24),
        "family": np.repeat(np.arange(6), 8),
        "language": np.tile(np.repeat([0, 1], 4), 6),
        "role": np.tile([0, 0, 1, 1], 12),
    }


def report():
    f = io.ROOT / "rtm-autoresearch-6642-prefix-repair-guard-data.json"
    if (
        io.sha(f) != PINS[6642]
        or io.sha(f.with_suffix(".npz")) != json.loads(f.read_text())["raw"]
    ):
        raise ValueError("Altered training archive")
    with np.load(f.with_suffix(".npz"), allow_pickle=False) as a:
        out = prepare({k: a[k] for k in ("family", "language", "current", "literal")})
    return {
        "run": 6754,
        "registration": REG,
        "sources": [PINS[6642]],
        "layout": "First development ticket per family and language, both roles, both placements. No histories, target labels or rewards loaded.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
