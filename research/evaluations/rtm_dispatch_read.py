"""R5962-63. Capture 208 displays and 104 isolated records with no scoring key."""

import sys
from pathlib import Path
from time import perf_counter

import rtm_context_read as capture
import torch

REG = "8a75dbbbd314391533c09f0b5b5393ed333c6ae6"
SOURCE = "4b29991214709ed088e610dc06c99694d9f57f4364f3c4d1c271e15fac2ac2ae"
io = capture.io


def run(name, model, data, out):
    x = io.load(data, SOURCE)
    if (
        set(x) != {"prompts", "records"}
        or x["prompts"].shape != (208,)
        or x["records"].shape != (104,)
    ):
        raise ValueError("Expected two lists of text only")
    torch.set_num_threads(4)
    n = {"qwen": 5962, "gemma": 5963}[name]
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{n}-prefix-dispatch-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    net, tok, revision, mapped = capture.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Expected frozen model")
    versions = [p._version for p in net.parameters()]
    before = capture.read.ordinary(net, tok)
    start = perf_counter()
    meta, raw = capture.capture(net, tok, x, name)
    seconds = perf_counter() - start
    if (
        not torch.equal(before, capture.read.ordinary(net, tok))
        or len(before) != 6
        or versions != [p._version for p in net.parameters()]
    ):
        raise ValueError("Frozen state drift")
    io.save(
        dest,
        dict(
            meta,
            run=n,
            source=SOURCE,
            registration=REG,
            name=name,
            revision=revision,
            mapped=mapped,
            ordinary=[6, 0],
            seconds=seconds,
            axes="Rows in shuffled prompt order. record_ fields in shuffled record order.",
        ),
        raw,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
