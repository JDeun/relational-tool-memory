"""R9283. Replay only available observations and inferred choices through both joins."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayconfirmfield_measure as trial
import rtm_repair_memodayfocuspair_data as focus
from rtm_prefix_locks import PINS

REG = "87a71b19f1bbb541c0f6e59ab4f9858d30a525ee"
NAMES = ("measure", "score", "verify")


def file(n, label):
    if n not in range(9283, 9286) or label != NAMES[n - 9283]:
        raise ValueError("Invalid answer transfer stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfieldanswers-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9283]), PINS[n])


def measure(bank, trace):
    import torch
    from rtm_repair_memodaygate_layer import GateMemory

    torch.set_num_threads(1)
    mem = GateMemory()
    left = torch.from_numpy(bank["left"])
    right = torch.from_numpy(bank["right"][0])
    mem.update(left, right)
    base = mem.relation.numpy().astype(np.int8)
    flips = (
        np.stack([trace["bits"][..., :16], trace["decision"]], axis=-1)
        .reshape(64, 4, 64, 5, 32)
        .repeat(2, axis=-1)
    )
    sign = np.empty((*flips.shape[:-1], 2, 64), np.int8)
    restored = np.empty_like(sign)
    for k in np.ndindex(flips.shape[:-1]):
        second = right.clone()
        second[..., 1] ^= torch.from_numpy(flips[k]).to(right.dtype)[None, :, None]
        mem.update(left, second)
        sign[k] = mem.relation.numpy()
        mem.update(left, right)
        restored[k] = mem.relation.numpy()
    return {"sign": sign, "restored": restored, "base": base}


def main(dest):
    out = dest / file(9283, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    io.save(
        out,
        {
            "run": 9283,
            "registration": REG,
            "sources": [PINS[9267], PINS[9280]],
            "layout": "Both tenant joins after acting on measured first-field responses and the second-field decisions. Rejoin original evidence after each step.",
        },
        measure(focus.read(9267), trial.read(9280)),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else io.ROOT)
