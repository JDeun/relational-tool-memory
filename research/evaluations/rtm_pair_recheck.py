"""R859. Select a second check using only the first two observed snapshots."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_temporal as temporal
import torch

b, ROOT, source = temporal.b, temporal.ROOT, temporal.source
fit = temporal.trust.fit
audit = temporal.trust.audit.second.audit
MODELS = ("olmo-1b", "qwen-2b")


def read_data():
    data = b.fresh.read(ROOT / "rtm-autoresearch-840-inputs.json.gz")["sets"]
    ref = b.fresh.read(ROOT / "rtm-autoresearch-840-olmo-1b.json.gz")
    assert source.study.digest(data) == ref["inputs"]
    return data


def encode(x):
    a = x[:, :, :2, 8:].reshape(*x.shape[:2], 16)
    np.testing.assert_allclose(a.reshape(*x.shape[:2], 2, 8).sum(-1), 0.5, rtol=0, atol=1e-12)
    return a


def rows(data):
    x = encode(np.asarray([s["x"] for s in data]))
    assert x.shape == (8, 32, 16)
    return [[0, m, 0.5] for m in x.reshape(-1, 16).tolist()]


def prepare(path):
    inputs = rows(read_data())
    b.fresh.write(path, {"rows": inputs})
    print(len(inputs), source.study.digest(inputs))
