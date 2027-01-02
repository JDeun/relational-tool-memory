"""R9238. New Qwen states under the frozen gate and source-mixing controls."""

import sys
from pathlib import Path

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodayonly_data as d
import torch
from rtm_repair_memodaygate_train import capture


def main(path, dest):
    out = dest / d.file(9238, "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    d.gate.read(9225)
    bank = d.read(9237)
    torch.set_num_threads(4)
    net, tok = q.load_checkpoint(path)
    versions = [p._version for p in net.parameters()]
    raw = capture(net, tok, False, evaluation=bank)
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Model changed or invalid states")
    d.io.save(
        out,
        {
            "run": 9238,
            "registration": d.REG,
            "sources": [d.PINS[k] for k in (9225, 9237)],
            "device": "cpu",
            "threads": 4,
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "layout": "Same frozen MLP, hooks and controls as R9226. Primary reader sees h only. Both sign branches and replay diagnostics included in timing.",
        },
        raw,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
