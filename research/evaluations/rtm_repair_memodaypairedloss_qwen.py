"""R9145. Same two intervention branches as R9120, new observations and reports."""

import sys
from pathlib import Path

import numpy as np
import qwen35_checkpoint as q
import rtm_repair_memodaypairedloss_data as data
import torch
from rtm_repair_memodayreflect_qwen import capture


def main(path, dest):
    out = dest / data.file(9145, "qwen").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    obs = data.read(9144)
    torch.set_num_threads(4)
    net, tok = q.load_checkpoint(path)
    versions = [p._version for p in net.parameters()]
    result = capture(net, tok, obs)
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(v).all() for v in result.values()
    ):
        raise ValueError("Model changed or nonfinite output")
    data.io.save(
        out,
        {
            "run": 9145,
            "registration": data.REG,
            "sources": [data.PINS[9144]],
            "revision": q.REVISION,
            "torch": str(torch.__version__),
            "device": "cpu",
            "layout": "Input to block 17, plain output, two measured memory branches, direction per evidence phase, full-forward and general checks. Seconds for shared prefix and branch replays are diagnostics only.",
        },
        result,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
