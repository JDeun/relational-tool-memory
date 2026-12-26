"""R5869/70. Batched, independently branched code-table baseline."""

import argparse
from pathlib import Path
from time import perf_counter

import rtm_prefix_table as core
import torch

reader = core.cache.reader
io = reader.io
SOURCE = "2366d23ef37cf95d6726b7e9c5280ee9d6ee5ea5402fcce06ea7aa2b5e4615b0"
REG = "18bcfbf2f83d521969a85e5de52b466700c734bf"


@torch.no_grad()
def run(
    name,
    model,
    data,
    out,
    kind="table",
    func=core.table,
    *,
    registered=None,
    source=SOURCE,
):
    torch.set_num_threads(4)
    n = {"table": 5869, "attention": 5871}[kind] + int(name == "gemma")
    n, registration = (n, REG) if registered is None else registered
    x = io.load(data, source)
    dest = out / f"rtm-autoresearch-{n}-prefix-{kind}-{name}.json"
    out.mkdir(exist_ok=True, parents=True)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    net, tok, revision, mapped = reader.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Expected a frozen checkpoint")
    labels = reader.alternatives(tok)[0]
    before = reader.ordinary(net, tok)
    versions = [p._version for p in net.parameters()]
    start = perf_counter()
    if kind == "table":
        logits, lengths, meta = func(net, tok, name, x, labels)
        raw = {"logits": logits, "lengths": lengths}
    else:
        meta, raw = func(net, tok, name, x, labels)
    seconds = perf_counter() - start
    after = reader.ordinary(net, tok)
    if (
        len(before) != 6
        or not before.isfinite().all()
        or not torch.equal(before, after)
        or versions != [p._version for p in net.parameters()]
    ):
        raise ValueError("Ordinary or model changed")
    io.save(
        dest,
        {
            "run": n,
            "registration": registration,
            "name": name,
            "revision": revision,
            "mapped": mapped,
            "source": source,
            "labels": labels,
            "ordinary": [6, 0],
            "seconds": seconds,
            **meta,
        },
        raw,
    )


def cli(kind="table", func=core.table):
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("qwen", "gemma"))
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()), kind=kind, func=func)


if __name__ == "__main__":
    cli()
