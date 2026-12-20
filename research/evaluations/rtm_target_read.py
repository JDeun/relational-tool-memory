"""R5994/95. Read only the new component and update records."""

import sys
from pathlib import Path
from time import perf_counter

import rtm_failure_log_read as read
import torch

REG = "c2219afcbacf9f98bcc009c625e89ef90309f9b3"
SOURCE = "ee712cd073ac0f06135147b4fcfa348507d215f833428e67d3f1e6b302d516ee"


def run(name, model, data, out):
    x = read.io.load(data, SOURCE)
    n = {"qwen": 5994, "gemma": 5995}[name]
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{n}-prefix-target-{name}.json"
    if set(x) != {"records"} or x["records"].shape != (192,):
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
            "source": SOURCE,
            "registration": REG,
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
