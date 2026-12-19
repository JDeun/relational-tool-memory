"""R834. Inject the result of the first provenance check, retaining the pre-check history."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_second_check as second
import torch

study, ROOT = second.study, second.ROOT
fit, b = study.fit, study.b
TRAIN = (803, 806, 820, 825)
TEST = tuple(second.audit.rep.families)
SHAPE = (8, 32, 4, 2, 2, 16)


def encode(raw, flags):
    # The first block is the compatibility-weighted joint law. No second receipt is used.
    joint = raw[..., 8:].reshape(*raw.shape[:-1], 4, 2)
    rows = []
    for i, order in enumerate(([0, 1, 2, 3], [0, 2, 1, 3])):
        prior = joint[..., order, :].reshape(*raw.shape[:-1], 8)
        keep = flags[..., i, None] == np.array([False, False, True, True] * 2)
        post = prior * keep
        post = post / post.sum(-1, keepdims=True) * 0.5
        off = np.concatenate([prior, prior], -1)
        on = np.concatenate([prior, post], -1)
        rows.append(np.stack([off, on], -2))
    x = np.stack(rows, -3)
    np.testing.assert_allclose(x.sum(-1), 1, rtol=0, atol=1e-12)
    assert np.isfinite(x).all() and x.min() >= 0
    return x


def read(v):
    a = b.fresh.read(ROOT / f"rtm-autoresearch-{v}-probe-evidence.json.gz")
    ref = json.loads((ROOT / f"rtm-autoresearch-{v}-forecast-commitment.json").read_bytes())
    assert a["sealed"]["runs"] == ref["runs"] and study.digest(a["sealed"]) == a["seal"] == ref["commitment"]
    return a


def inputs():
    batch = []
    for version, raw, _, _ in study.veto.panels():
        family, s = study.check.sources(version)
        batch.append(encode(raw[:, :, 0], study.check.receipts(family, s)))
    for v in (825, *TEST):
        arc = read(v)
        s = arc["sealed"]
        raw = np.array([r[1] for r in s["rows"]]).reshape(2, 32, 4, 16)[0]
        flags = np.asarray(s["flags"], bool)
        family = study.probe if v == 825 else None
        if family:
            actual = study.check.receipts(family, s)
        else:
            with second.audit.rep.activate(v):
                actual = study.check.receipts(study.probe, s)
        np.testing.assert_array_equal(flags, actual)
        x = encode(raw, flags)
        np.testing.assert_allclose(
            2 * x[..., 1, 9::2].sum(-1), np.asarray(s["predictions"]["checked"])[:, :, 0], rtol=0, atol=1e-12
        )
        batch.append(x)
    raw = np.stack(batch)
    assert raw.shape == SHAPE
    return [[0, a, 0.5] for a in raw.reshape(-1, 16).tolist()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = inputs()
    b.fresh.write(args.output, {"rows": rows})
    print(len(rows), study.digest(rows))
