"""R1100. Replay the original observation ledger into target-blind path factors."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import rtm_age_filter as age
import rtm_aligned_evidence as history
import torch

b, root = history.b, history.root
PATH = root / "rtm-autoresearch-1100-factors.json"
FIELDS = ("first", "prior", "blank", "observed", "fault", "same")


def factors(initial, rows, ledger):
    state = history.states.state(initial)
    assert len(ledger) == 8 and state.error == 0.01
    first = (state.fixed + state.waiting).numpy()
    prior = state.entry.sum(0)[0].numpy()
    blank, obs, fault, same = [], [], [], []
    for t, (table, base, point, r) in enumerate(rows):
        row = (table.numpy(), base.numpy(), point, r)
        x, y, w = age.decode(row, ledger.get(t), state.error)
        blank.append(row[1].reshape(len(first), -1, 2).sum(-2))
        obs.append(x)
        fault.append(y)
        same.append(w)
    return (first, prior, *map(np.stack, (blank, obs, fault, same)))


def digest(values):
    checksum = hashlib.sha256()
    for field, x in zip(FIELDS, values, strict=True):
        assert x.dtype == np.float64 and np.isfinite(x).all() and x.min() >= 0
        checksum.update(str((field, x.shape)).encode())
        checksum.update(x.astype("<f8", copy=False).tobytes())
    return checksum.hexdigest()


def load(folder, v):
    with np.load(folder / f"factors-{v}.npz", allow_pickle=False) as f:
        assert int(f["version"]) == v
        data = tuple(f[k] for k in FIELDS)
        assert digest(data) == str(f["checksum"])
    return data


def build(folder, start, stop):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    for i, v, entry, flags in history.entries(start, stop):
        path = folder / f"factors-{v}.npz"
        if not path.exists():
            parts = [
                factors(*args)
                for args in history.states.initial_states(weights, entry, i, flags, 2)
            ]
            data = tuple(map(np.stack, zip(*parts, strict=True)))
            assert data[0].shape == (32, 99)
            checksum = digest(data)
            with path.open("xb") as out:
                np.savez_compressed(
                    out,
                    version=v,
                    checksum=checksum,
                    **dict(zip(FIELDS, data, strict=True)),
                )
        print(i, v, digest(load(folder, v)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--range", nargs=2, type=int, default=(0, 16))
    args = parser.parse_args()
    torch.set_num_threads(1)
    build(args.folder, *args.range)
