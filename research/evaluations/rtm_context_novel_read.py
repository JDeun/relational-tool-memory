"""R5849/50. Encode only the new 12 tools using the original frozen development pass."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_context_bind as bind
import torch

io, read = bind.io, bind.read
REG = "be3a1aaef672e4fdd4cc4ba651876f844481fb7d"
RUN = {"qwen": 5849, "gemma": 5850}


def run(name, model, data, out):
    torch.set_num_threads(4)
    saved = io.load(data, bind.SOURCE[name])
    original = json.loads(data.read_text())
    inputs = io.load(
        data.with_name("rtm-autoresearch-5848-context-text.json"),
        "e7bbbcb35045cd63aab4b39e95357f451cadfc7f4df4d44f3913a0775e103941",
    )
    original_text = io.load(
        data.with_name("rtm-autoresearch-5838-context-text.json"), bind.capture.SOURCE
    )
    rows = np.flatnonzero(inputs["prompts"] != original_text["prompts"])
    records = np.flatnonzero(inputs["records"] != original_text["records"])
    if (
        len(rows) != 96
        or len(records) != 72
        or not np.array_equal(original_text["ids"], inputs["ids"])
    ):
        raise ValueError("Changed development inputs or unexpected transfer rows")
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{RUN[name]}-context-novel-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    net, tok, revision, mapped = read.reader(name, model, out)
    if (
        revision != original["revision"]
        or net.training
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Unverified model")
    before = read.ordinary(net, tok)
    versions = [p._version for p in net.parameters()]
    start = perf_counter()
    sub = {"records": inputs["records"][records], "prompts": inputs["prompts"][rows]}
    meta, replacement = bind.capture.capture(net, tok, sub, name)
    for key in ("mlpInput", "residual", "gate", "logits", "hidden"):
        saved[key][rows] = replacement[key]
    for key in ("record_mlpInput", "record_hidden"):
        saved[key][records] = replacement[key]
    # Replay full-model interventions using the original batch sizes of
    # the changed questions rather than the union of both token-length sets.
    status, raw = bind.evaluate(net, tok, name, saved, inputs, original, live_rows=rows)
    after = read.ordinary(net, tok)
    if not torch.equal(before, after) or versions != [
        p._version for p in net.parameters()
    ]:
        raise RuntimeError("Control drift")
    io.save(
        dest,
        {
            "run": RUN[name],
            "registration": REG,
            "revision": revision,
            "source": bind.SOURCE[name],
            "text": "e7bbbcb35045cd63aab4b39e95357f451cadfc7f4df4d44f3913a0775e103941",
            "name": name,
            "mapped": mapped,
            "seconds": perf_counter() - start,
            "ordinary": [6, 0],
            "readout": meta,
            "axes": "as context-bind with repl_ subset of read activations; row and record indices refer to original shuffled axes",
            **status,
        },
        {
            **raw,
            "rows": rows,
            "records": records,
            **{"repl_" + k: v for k, v in replacement.items()},
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUN)
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
