"""R6157–58. Frozen cohort replay with identical update counts, paired or original."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_bridge_fit as base
import torch

REG = "237397b8ac490aa6f225ab9b4a7637a6afa8f49b"
SOURCE = "732233e68727eaf847b93d10436f17fc16ef7f7c9c9bb150e11aaef188e86778"
io = base.io


def run(name, model, root, out):
    torch.set_num_threads(4)
    n = {"qwen": 6157, "gemma": 6158}[name]
    dest = out / f"rtm-autoresearch-{n}-prefix-repair-balance-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(root / "rtm-autoresearch-6156-prefix-repair-balance-data.json", SOURCE)
    x = np.concatenate([a["prompts"], base.fit.ordinary.prompts()])
    capture = base.reader.capture
    net, tok, rev, mapped = capture.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Unfrozen model")
    versions = [p._version for p in net.parameters()]
    before = capture.read.ordinary(net, tok)
    meta, rows = capture.capture(
        net, tok, {"prompts": x.ravel(), "records": np.array(["Error:"])}, name
    )
    details = []
    saved = []
    for prefix in ("", "paired_"):
        cohort = {
            k: a[prefix + k]
            for k in a
            if not k.startswith("paired_") and k != "prompts"
        }
        record, arrays = base.fit_cohort(
            name, cohort, x, net, tok, meta, rows, versions, before
        )
        details.append(record)
        saved.append(arrays)
    io.save(
        dest,
        {
            "run": n,
            "name": name,
            "source": SOURCE,
            "registration": REG,
            "revision": rev,
            "mapped": mapped,
            "arms": base.ARMS,
            "seed": base.SEED,
            "variants": ["original", "paired"],
            "details": details,
        },
        {k: np.stack([s[k] for s in saved]) for k in saved[0]},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
