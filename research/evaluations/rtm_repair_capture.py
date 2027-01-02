"""R6080/81. Capture deduplicated frozen queries for two-field error localization."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_context_read as capture
import rtm_trace_suspend_ordinary as ordinary
import torch

REG = "9db354aeaed9d37ba206fac732e71b8db09b871a"
SOURCE = "7d3df93c22d46b006120db0267be4a093cacb21603684fd9cdde9e5cf315ac05"
io = capture.io
FIELDS = ("mlpInput", "residual", "gate", "logits")


def texts(x):
    p = x["prompts"]
    if p.shape != (24, 6, 2):
        raise ValueError("Expected 24 function pairs")
    a = np.concatenate((p.ravel(), ordinary.prompts().ravel()))
    return np.unique(a, return_inverse=True)


def run(name, model, path, out):
    torch.set_num_threads(4)
    n = {"qwen": 6080, "gemma": 6081}[name]
    dest = out / f"rtm-autoresearch-{n}-prefix-repair-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(path, SOURCE)
    prompts, reverse = texts(a)
    net, tok, rev, mapped = capture.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Expected frozen model")
    versions = [p._version for p in net.parameters()]
    before = capture.read.ordinary(net, tok)
    start = perf_counter()
    meta, v = capture.capture(
        net, tok, {"prompts": prompts, "records": np.array(["Error:"])}, name
    )
    elapsed = perf_counter() - start
    if not torch.equal(before, capture.read.ordinary(net, tok)) or versions != [
        p._version for p in net.parameters()
    ]:
        raise ValueError("Backbone changed")
    io.save(
        dest,
        {
            "name": name,
            "run": n,
            "registration": REG,
            "source": SOURCE,
            "revision": rev,
            "mapped": mapped,
            "ordinary": [len(before), 0],
            "seconds": elapsed,
            "unique": len(prompts),
            "layout": "Unique sorted text, reverse expands to 24 x 6 x 2 followed by 24 x 2 ordinary question orders. No target key used.",
            **meta,
        },
        {"reverse": reverse, **{k: v[k] for k in (*FIELDS, "tokens", "lengths")}},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
