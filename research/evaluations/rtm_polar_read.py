"""R6000/01. Read only the new component and update records."""

import sys
from pathlib import Path
from time import perf_counter

import rtm_failure_log_read as read
import torch

REG = "103a148b372911cd34886f913f39136e6c90431f"
SOURCE = "fba32119b0d9a71f91c1fcb42de94a25566e67e2b4ca076ed16968982f7ea7a2"


def run(
    name,
    model,
    data,
    out,
    *,
    source=SOURCE,
    registration=REG,
    start=6000,
    label="polar",
    count=192,
):
    x = read.io.load(data, source)
    n = {"qwen": start, "gemma": start + 1}[name]
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{n}-prefix-{label}-{name}.json"
    if set(x) != {"records"} or x["records"].shape != (count,):
        raise ValueError("Only isolated records expected")
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    torch.set_num_threads(4)
    net, tok, revision, mapped = read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Expected frozen model")
    versions = [p._version for p in net.parameters()]
    before = read.ordinary(net, tok)
    start = perf_counter()
    meta, raw = read.read(net, tok, x["records"])
    seconds = perf_counter() - start
    if (
        len(before) != 6
        or not torch.equal(before, read.ordinary(net, tok))
        or versions != [p._version for p in net.parameters()]
    ):
        raise ValueError("State drift")
    read.io.save(
        dest,
        {
            "records": meta,
            "run": n,
            "source": source,
            "registration": registration,
            "name": name,
            "revision": revision,
            "mapped": mapped,
            "ordinary": [6, 0],
            "seconds": seconds,
            "axes": "Shuffled records.",
        },
        raw,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
