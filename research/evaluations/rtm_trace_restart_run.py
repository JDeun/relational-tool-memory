"""R6054/55. Read both frozen RTM variants on the paired onset test, without fitting."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_clause_adapter as adapter
import rtm_trace_run as base
import torch
from torch import nn

io = base.io
REG = "d3e194c19b2dec06e63c163d817f5e8f628cdc71"
SOURCE = "1a57936dc9b69fe0c0683b406fcce8c052d1003162b1f6834d46de3fae006d62"


@torch.no_grad()
def run(name, model, path, out):
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True, parents=True)
    n = {"qwen": 6054, "gemma": 6055}[name]
    dest = out / f"rtm-autoresearch-{n}-prefix-restart-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    v = io.load(path, SOURCE)
    m = json.loads(path.read_text())
    net, tok, rev, mapped = base.capture.read.reader(name, model, out)
    if (
        m["registration"] != REG
        or rev != m["revisions"][n - 6054]
        or net.training
        or any(t.requires_grad for t in net.parameters())
    ):
        raise ValueError("Checkpoint mismatch")
    versions = [t._version for t in net.parameters()]
    before = base.capture.read.ordinary(net, tok)
    meta, values = base.capture.capture(
        net, tok, {"prompts": v["prompts"], "records": np.array(["Transfer:"])}, name
    )
    fields = {k: values[k][None] for k in ("mlpInput", "residual", "gate", "logits")}
    w = adapter.TwoWrites(net, name, fields, meta)
    x = torch.from_numpy(v["query"])
    new = base.Writer(72, w)
    prior = base.Writer(72, w)
    units = len(v[name + "_new_outside_0.bias"])
    external = nn.Sequential(nn.Linear(72, units), nn.Tanh(), nn.Linear(units, 1))
    for policy, prefix in (
        (new, "new_inside_"),
        (prior, "old_inside_"),
        (external, "new_outside_"),
    ):
        state = {
            k: torch.from_numpy(v[name + "_" + prefix + k]) for k in policy.state_dict()
        }
        policy.load_state_dict(state)
        policy.eval()
    start = perf_counter()
    result = []
    for block in x.split(128):
        rel = block.clone()
        rel[:, :36] = 0
        result.append(
            torch.stack([new(block), new(rel), external(block).flatten(), prior(block)])
        )
    scores = torch.cat(result, dim=1).numpy()
    seconds = perf_counter() - start
    live = []
    sub = [0, 104, 2945, 8191]
    for p in (prior, new):
        inp = p.inputs(x[sub])
        _, y = w.read(inp)
        check, err = adapter.tail.live(
            net,
            tok,
            np.tile(v["prompts"], 4),
            torch.stack([inp, inp]).flatten(1, 2).numpy(),
            torch.stack([y, y]).flatten(1, 2).numpy(),
            w.ids,
        )
        live.append([len(set(check)), max(err)])
    off = float((w.read(w.x)[1] - w.raw).abs().max())
    if (
        off > 1e-3
        or not np.isfinite(scores).all()
        or not torch.equal(before, base.capture.read.ordinary(net, tok))
        or len(before) != 6
        or versions != [t._version for t in net.parameters()]
    ):
        raise ValueError("Frozen readout check failed")
    io.save(
        dest,
        {
            "run": n,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "source": SOURCE,
            "registration": REG,
            "layout": "Rows joint, relation, outside, original. Columns random query order.",
            "live": live,
            "offGap": off,
            "seconds": seconds,
            "rows": 6 * len(x),
            "ordinary": [6, 0],
        },
        {**fields, "scores": scores},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(a) for a in sys.argv[2:]))
