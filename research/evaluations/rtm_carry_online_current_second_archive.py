"""R3171–3175. Reconstruct two-record posteriors on five earlier observation panels."""

import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_second_panel as panel
import rtm_carry_online_current_verification_regimes as archive
import torch

TRIALS = tuple(archive.TRIALS)
PATHS = {
    n: panel.PATH.with_name(f"rtm-autoresearch-{i}-second.npz")
    for i, n in enumerate(TRIALS, 3171)
}


def source(n):
    d, stops, _, choices, key = archive.inputs(n)
    h, p = np.indices(d["flips"].shape)
    first = np.stack([choices[h, p, stop] for stop in stops])
    arrival = d["steps"][h, stops] + panel.DEPTH
    assert (arrival <= d["steps"][None, :, panel.N - 1, None]).all()
    one = np.where(
        np.arange(64) >= arrival[..., None], d["verified"][h, p, first], d["base"]
    )
    return d, stops, first, one, key


def prepare(n):
    d, _, first, one, key = source(n)
    with patch.object(archive.reference, "panel", archive.TRIALS[n].panel):
        doc = panel.collect(
            archive.reference.rows(), d["steps"], d["flips"], d["base"], first, one
        )
    panel.check(doc, d["steps"], d["flips"], first, one)
    return {**doc, "source": np.array(key), "trial": np.array(n)}


def load(n, lock):
    assert panel.seal.sha(PATHS[n]) == lock
    with np.load(PATHS[n]) as f:
        doc = {k: f[k] for k in f.files}
    d, stops, first, one, key = source(n)
    assert n == int(doc["trial"]) and str(doc["source"]) == key
    panel.check(doc, d["steps"], d["flips"], first, one)
    return d, stops, first, one, doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    for run in map(int, sys.argv[1:]):
        panel.frozen.model.save(PATHS[run], prepare(run))
