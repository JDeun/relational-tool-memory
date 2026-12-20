"""Preserve training labels only. Keep calibration and test groups mixed for learning."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_dispatch_text as release
from rtm_prefix_locks import PINS

io = release.io
MODELS = ("qwen", "gemma")
REG = release.REG


def shuffle():
    return np.r_[
        np.arange(40), np.random.default_rng(596102).permutation(np.arange(40, 104))
    ]


def build(name):
    i = MODELS.index(name)
    n = 5962 + i
    path = release.prior.data.file(n, "dispatch-" + name)
    x = io.load(path, PINS[n])
    meta = json.loads(path.read_text())
    if not (
        meta["registration"] == REG
        and meta["name"] == name
        and meta["run"] == n
        and meta["source"] == PINS[5961]
        and meta["ordinary"] == [6, 0]
        and meta["residualError"] <= 1e-3
    ):
        raise ValueError("Wrong capture")
    prompts = io.load(release.DEST, PINS[5961])["prompts"]
    a, b = release.order()
    ids = np.argsort(a).reshape(104, 2)[shuffle()]
    record = np.argsort(b)[shuffle()]
    feed = {key: x[key][ids] for key in ("mlpInput", "residual", "gate", "logits")}
    feed.update(record=x["record_hidden"][record], prompts=prompts[ids])
    return {
        "run": 5964 + i,
        "name": name,
        "registration": REG,
        "revision": meta["revision"],
        "question": meta["question"],
        "source": PINS[n],
    }, feed


if __name__ == "__main__":
    name, dest = sys.argv[1:]
    io.save(Path(dest), *build(name))
