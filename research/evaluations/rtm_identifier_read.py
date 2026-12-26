"""R5854/55. Frozen identifier queries, internal writes, direct reads and in-prompt tables."""

import argparse
from pathlib import Path
from time import perf_counter

import rtm_context_bind as bind
import torch

io = bind.io
REG = "2b84270aa16bba1405aa15d17e4e98439acb2fe0"
SOURCE = "e27feb5c953ba9849c984d299ed2891eba841fe7de24807c1876e3338f475278"
RUN = {"qwen": 5854, "gemma": 5855}


def run(name, model, data, out):
    torch.set_num_threads(4)
    x = io.load(data, SOURCE)
    if set(x) != {"records", "prompts", "devNotes", "ids", "direct", "table"} or x[
        "ids"
    ].shape != (112, 3):
        raise ValueError("Unexpected inputs")
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{RUN[name]}-identifier-read-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    net, tok, revision, mapped = bind.read.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Unfrozen model")
    before = bind.read.ordinary(net, tok)
    versions = [p._version for p in net.parameters()]
    start = perf_counter()
    meta, query = bind.capture.capture(
        net, tok, {k: x[k] for k in ("records", "prompts")}, name
    )
    read_time = perf_counter() - start
    status, tape = bind.evaluate(
        net, tok, name, query, {k: x[k] for k in ("prompts", "devNotes", "ids")}, meta
    )
    write_time = perf_counter() - start - read_time
    results = {**query, **tape, "queryLogits": query["logits"]}
    timings = {"queryAndRecords": read_time, "writeWithAudits": write_time}
    for group in ("direct", "table"):
        clock = perf_counter()
        seen, values = bind.read.read(net, tok, x[group])
        if seen["tokenIds"] != meta["question"]["tokenIds"]:
            raise ValueError("Changed answer tokens")
        meta[group] = seen
        results.update({group + "_" + k: v for k, v in values.items()})
        timings[group] = perf_counter() - clock
    after = bind.read.ordinary(net, tok)
    if (
        len(before) != 6
        or not torch.isfinite(before).all()
        or not torch.equal(before, after)
        or versions != [p._version for p in net.parameters()]
    ):
        raise ArithmeticError("Ordinary outputs or model weights changed")
    io.save(
        dest,
        {
            "run": RUN[name],
            "registration": REG,
            "revision": revision,
            "source": SOURCE,
            "name": name,
            "ordinary": [6, 0],
            "mapped": mapped,
            "seconds": timings,
            "axes": "112 queries. queryLogits is frozen, logits indexes 8 writes, bad swaps A/B records. direct and table are 224 ordered displays each.",
            **status,
            **meta,
        },
        results,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUN)
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
