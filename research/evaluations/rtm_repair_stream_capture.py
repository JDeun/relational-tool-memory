"""R6272/73. Frozen-language representations, no training or inspection choices."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_notice_run as old
import torch

io = old.io
REG = "56b49ccdf112ba004661649ce2a6fa03913f07eb"
SOURCE = "62e3e0976f805d5a1aea903e31fb7e7ed3371b980c3249bf7450b97d1a722f17"
MODELS = {"qwen": 6272, "gemma": 6273}


def run(name, model, root, out):
    torch.set_num_threads(4)
    dest = out / f"rtm-autoresearch-{MODELS[name]}-prefix-repair-stream-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(root / "rtm-autoresearch-6271-prefix-repair-stream-data.json", SOURCE)
    start = perf_counter()
    net, tok, revision, mapped = old.capture.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Expected frozen model")
    prompts = np.concatenate([a["current"], a["past"].reshape(24, 2), a["ordinary"]])
    meta, rows = old.capture.capture(
        net, tok, {"prompts": prompts.ravel(), "records": np.array(["Release:"])}, name
    )
    sim, sign = old.signals(a, rows["mlpInput"][:144].reshape(72, 2, -1))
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
            "layout": "Paired display orders for 48 current, 24 historical and 24 ordinary controls. Similarities and history signs are obtained without future labels.",
        },
        {
            "similarity": sim.numpy(),
            "signs": sign.numpy(),
            **{k: rows[k] for k in old.FIELDS},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
