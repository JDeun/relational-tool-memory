"""R5977-78. Capture 384 displays and 192 isolated records with no scoring key."""

import sys
from pathlib import Path
from time import perf_counter

import rtm_context_read as capture
import torch

REG = "a2dd8f0b647d2a5a259e57beb8021f323b6f3023"
SOURCE = "b614b1f04b0a7fd97fd8852267f58bdfa68b2f2610a387bbd9ca9f43f77319a5"
io = capture.io


def run(name, model, data, out):
    x = io.load(data, SOURCE)
    if (
        set(x) != {"prompts", "records"}
        or x["prompts"].shape != (384,)
        or x["records"].shape != (192,)
    ):
        raise ValueError("Expected two lists of text only")
    torch.set_num_threads(4)
    n = {"qwen": 5977, "gemma": 5978}[name]
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{n}-prefix-clause-{name}.json"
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
