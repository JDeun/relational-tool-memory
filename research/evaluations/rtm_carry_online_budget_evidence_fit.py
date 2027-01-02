"""R4786–4800. Write same-time posterior changes into the left memory."""

import argparse
import json
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_verified_write as train
import torch

ROOT = train.ROOT
REGISTER = "21ee32a65e7beedad524375d20fd808c849d8e9a"
REF = ROOT / "rtm-autoresearch-4664-verified-score.json"
LOCK = "8ae353e6e3e0213056eca5e1533a60625800142cafcb5a23e41b1d5ec0f8fc9f"
TIMES = ROOT / "rtm-autoresearch-4800-evidence-times.json"
base = train.material


def path(seed, kind="both"):
    start, label = {
        "both": (4786, "write"),
        "untied": (4791, "untied"),
        "replay": (4796, "replay"),
    }[kind]
    return (
        ROOT
        / f"rtm-autoresearch-{start + train.SEEDS.index(seed)}-evidence-{label}.npz"
    )


def difference(both, first):
    assert both.shape == first.shape
    for p in (both, first):
        assert p.min() >= 0 and p.sum(-1).max() <= 1 + 1e-12
    delta = both - first
    np.testing.assert_allclose(delta + first, both, rtol=0, atol=2e-16)
    np.testing.assert_allclose(
        -delta.sum(-1), (1 - both.sum(-1)) - (1 - first.sum(-1)), rtol=0, atol=1e-15
    )
    assert abs(delta).max() <= 1 + 1e-12
    return delta


def checked():
    assert train.model.sha(REF) == LOCK
    ((x, keep, b, c), locks, features), tables, hashes = base()
    assert hashes == json.loads(REF.read_text())["inputs"]
    first = []
    for i in range(5):
        with np.load(train.state.path(i)) as z:
            first.append(z["state"][0])
    prev = np.stack(first)
    source = x.numpy().reshape(5, 2, 256, 2, 9, 16)
    data = source.copy()
    data[..., 4:7] = difference(source[..., 4:7], prev)
    new = np.repeat(tables[:1], 3, axis=0)
    new[0, :, 4:7] = difference(tables[0, :, 4:7], tables[1, :, 4:7])
    new[1, :, 4:7] = 0
    new[2, :, 4:7] = -new[0, :, 4:7]
    for i, n in enumerate(train.state.RUNS[5:], 5):
        with np.load(train.state.path(i)) as z:
            a = z["state"]
            for j, k in enumerate(("initial", "refresh")):
                use = features[f"{n}_{k}_use"]
                ix = features[f"{n}_{k}_index"]
                observed = (a[1] - a[0])[:, :, j][:, use].reshape(-1, 3)
                np.testing.assert_array_equal(observed, new[0, ix, 4:7])
    for sl in (slice(None, 4), slice(7, None)):
        np.testing.assert_array_equal(source[..., sl], data[..., sl])
        np.testing.assert_array_equal(tables[..., sl], new[..., sl])
    features = {**features, "x": new[0]}
    active = data.reshape(2560, 2, 9, 16)[keep.numpy()][..., 4:7].reshape(-1, 3)
    assert active.shape == (32742, 3)

    def stats(a):
        pos = int((abs(a).max(-1) > 1e-12).sum())
        assert pos > 0
        return {
            "nonzero": pos,
            "count": len(a),
            "meanL1": float(abs(a).sum(-1).mean()),
            "maxAbs": float(abs(a).max()),
        }

    summary = {
        "registration": REGISTER,
        "source": LOCK,
        "training": stats(active),
        "stored": stats(new[0, :, 4:7]),
    }
    batch = torch.from_numpy(data.reshape(x.shape)), keep, b, c
    return ((batch, locks, features), new, hashes), summary


def material():
    return checked()[0]


@contextmanager
def fitted():
    with (
        patch.object(train, "path", path),
        patch.object(train, "TIMES", TIMES),
        patch.object(train, "material", material),
        patch.object(train, "ARMS", ("both", "zero", "reverse")),
    ):
        yield


if __name__ == "__main__":
    torch.set_num_threads(4)
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("check", "train", "controls"))
    p.add_argument("checkpoint", nargs="?")
    a = p.parse_args()
    if a.mode == "check":
        print(json.dumps(checked()[1], sort_keys=True, indent=2, allow_nan=False))
    elif not a.checkpoint:
        p.error("checkpoint required")
    else:
        with fitted():
            if a.mode == "train":
                train.train(a.checkpoint)
            else:
                train.controls(a.checkpoint)
