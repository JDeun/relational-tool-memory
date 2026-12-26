"""R6284/85. Frozen-language representations, no training or inspection choices."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_notice_run as old
import torch

io = old.io
REG = "a1c1fd96c4014ff1a7d8566a9c8e4cbae72c8db6"
SOURCE = "65f397e053cf9580f9b6e26fd512dfbc3fd5e52c2f7f5de1e2cf3d6e28eeb3f0"
MODELS = {"qwen": 6284, "gemma": 6285}


def run(name, model, root, out):
    torch.set_num_threads(4)
    dest = out / f"rtm-autoresearch-{MODELS[name]}-prefix-repair-center-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(root / "rtm-autoresearch-6283-prefix-repair-center-data.json", SOURCE)
    start = perf_counter()
    net, tok, revision, mapped = old.capture.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Expected frozen model")
    prompts = a["current"]
    meta, rows = old.capture.capture(
        net, tok, {"prompts": prompts.ravel(), "records": np.array(["Release:"])}, name
    )
    io.save(
        dest,
        {
            "run": MODELS[name],
            "registration": REG,
            "source": SOURCE,
            "name": name,
            "revision": revision,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            **meta,
            "layout": "Paired display orders for 48 new notices only.",
        },
        {**{k: rows[k] for k in old.FIELDS}},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
