"""R5942-43. Capture 192 displays and 144 isolated records with no scoring key."""

import sys
from pathlib import Path
from time import perf_counter

import rtm_context_read as capture
import torch

REG = "da0d470a8e90d6a481fc38d9a428f3b6548bf0ba"
SOURCE = "a8bbb5ea1c974e3877a80d1e41e44f8673c92a6f90cafb6a8c7842d61e54208b"
io = capture.io


def run(name, model, data, out):
    x = io.load(data, SOURCE)
    if (
        set(x) != {"prompts", "records"}
        or x["prompts"].shape != (192,)
        or x["records"].shape != (144,)
    ):
        raise ValueError("Expected two lists of text only")
    torch.set_num_threads(4)
    n = {"qwen": 5942, "gemma": 5943}[name]
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{n}-prefix-reliance-{name}.json"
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
