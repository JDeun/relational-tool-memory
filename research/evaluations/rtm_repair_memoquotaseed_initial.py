"""Recreate CPU initializations on the original host without loading a language model."""

import sys
from pathlib import Path

import numpy as np
import torch
from rtm_repair_memoquotaseed_run import Memory, fingerprint, p


def export(source, name, path):
    raw = source.with_suffix(".npz")
    n = 8072 + p.MODELS.index(name)
    if source.name != p.file(n, name).name:
        raise ValueError("Unexpected initialization source")
    with np.load(raw, allow_pickle=False) as data:
        width = data["slot_write.0.weight"].shape[-2]
        np.testing.assert_array_equal(data["seeds"], p.SEEDS)
        observed = data["initial"]
    states = []
    with torch.random.fork_rng(devices=[]):
        for i, seed in enumerate(p.SEEDS):
            torch.manual_seed(seed)
            mem = Memory(width)
            digest = fingerprint(mem)
            np.testing.assert_array_equal(
                observed[i], np.broadcast_to(digest, observed[i].shape)
            )
            states.append({k: v.detach().numpy() for k, v in mem.state_dict().items()})
    with path.open("xb") as f:
        np.savez_compressed(
            f, **{k: np.stack([s[k] for s in states]) for k in states[0]}
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    export(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
