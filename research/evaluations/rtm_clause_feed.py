"""R5979–80. Supply record references but hide the nontraining role assignments."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_clause_text as text
from rtm_prefix_locks import PINS

REG = text.REG
io = text.io
MODELS = ("qwen", "gemma")
file = text.data.file


def shuffle():
    return np.r_[
        np.arange(64), np.random.default_rng(597602).permutation(np.arange(64, 192))
    ]


def links():
    ids = np.arange(192).reshape(48, 2, 2)
    rows = []
    for pair in ids:
        for i in (0, 1):
            for j in (0, 1):
                rows.append([pair[0, [i, 1 - i]], pair[1, [j, 1 - j]]])
    return np.asarray(rows)


def build(name):
    i = MODELS.index(name)
    n = 5977 + i
    path = file(n, "clause-" + name)
    x = io.load(path, PINS[n])
    m = json.loads(path.read_text())
    if not (
        m["name"] == name
        and m["registration"] == REG
        and m["source"] == PINS[5976]
        and m["run"] == n
        and m["ordinary"] == [6, 0]
        and m["residualError"] <= 1e-3
    ):
        raise ValueError("Wrong backbone capture")
    displays = io.load(text.DEST, PINS[5976])
    a, b = text.order()
    ids = np.argsort(a).reshape(192, 2)[shuffle()]
    fields = np.argsort(b)[links()[shuffle()]]
    feed = {k: x[k][ids] for k in ("mlpInput", "residual", "gate", "logits")}
    feed.update(
        prompts=displays["prompts"][ids], record=x["record_hidden"], index=fields
    )
    return {
        "run": 5979 + i,
        "name": name,
        "registration": REG,
        "revision": m["revision"],
        "source": PINS[n],
        "question": m["question"],
    }, feed


if __name__ == "__main__":
    name, dest = sys.argv[1:]
    io.save(Path(dest), *build(name))
