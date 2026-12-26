"""R6006/7. Inject corrected, reversed and restored role signals in a neutral readout."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_clause_adapter as adapter
import rtm_context_read as capture
import torch

read = capture.read
io = read.io
SOURCE = "1f11fbe72d9697313852eee8476541994b9f83a8ae0748757e1aa54e5ab2d347"
REG = "9563b41c1d2a70b85e1a5dcb14573a94e1d6ebc0"


@torch.no_grad()
def evaluate(net, tok, name, x):
    meta, base = capture.capture(
        net, tok, {"prompts": x["prompts"], "records": np.array(["Endpoint:"])}, name
    )
    inputs = {k: base[k][None] for k in ("mlpInput", "residual", "gate", "logits")}
    w = adapter.TwoWrites(net, name, inputs, meta)
    dirs = torch.from_numpy(x[name + "_directions"]).float()
    axes = torch.from_numpy(x[name + "_axes"]).float()
    if axes.shape != (2, 192, 2) or dirs.shape != (2, w.x.shape[-1]):
        raise ValueError("Writer dimensions")
    # Repeat the exact neutral context across 192 requests. Every hypothetical
    # inspection outcome has the opposite outcome as its counterfactual.
    arms = torch.stack(
        [
            axes,
            torch.zeros_like(axes),
            axes * torch.tensor([1.0, 0.0]),
            axes * torch.tensor([0.0, 1.0]),
        ],
        dim=1,
    )
    scores = []
    hidden = []
    ratios = []
    live = []
    for bit in (0, 1, 0):
        signs = torch.tensor([1.0, -1.0])[:, None, None, None, None]
        values = w.shifted(arms[bit], dirs, signs)
        ratios.append(
            float((torch.linalg.vector_norm(values - w.x, dim=-1) / w.norm).max())
        )
        h, y = w.read(values)
        scores.append(y)
        hidden.append(h[0, 0])
        if len(scores) < 3:
            subset = [0, 49, 103, 178]
            rows = values[0, [1, 0]][:, subset].flatten(1, 2).numpy()
            expected = y[0, [1, 0]][:, subset].flatten(1, 2).numpy()
            checked, errors = adapter.tail.live(
                net, tok, np.tile(x["prompts"], 4), rows, expected, w.ids
            )
            live.append([len(set(checked)), max(errors)])
    if not torch.equal(scores[0], scores[2]) or not torch.equal(hidden[0], hidden[2]):
        raise ArithmeticError("Role state restoration failed")
    y = torch.stack(scores)
    gap = float((y[:, :, 1] - w.raw).abs().max())
    changed = int((hidden[0] != hidden[1]).any(-1).sum())
    # If a calibrated reader ignores a probe for a particular history,
    # the two evidence branches can produce identical write vectors.
    expected_change = int((axes[0] != axes[1]).any(-1).sum()) * 2
    if (
        changed != expected_change
        or not y.isfinite().all()
        or gap > 1e-3
        or max(ratios) > 0.20001
    ):
        raise ArithmeticError((changed, gap, max(ratios)))
    return {
        "capture": meta,
        "live": live,
        "changed": changed,
        "offGap": gap,
        "ratio": max(ratios),
        "tailRows": 3 * 2 * 4 * 192 * 2,
    }, {
        **inputs,
        "logitsTail": y.numpy(),
        "jointState": torch.stack(hidden).numpy(),
        "ratios": np.array(ratios),
    }


def run(
    name,
    model,
    path,
    out,
    *,
    start=6006,
    label="patch",
    source=SOURCE,
    registration=REG,
):
    torch.set_num_threads(4)
    n = {"qwen": start, "gemma": start + 1}[name]
    x = io.load(path, source)
    m = json.loads(path.read_text())
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{n}-prefix-{label}-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    net, tok, rev, mapped = read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != m["revisions"][m["models"].index(name)]
        or m["registration"] != registration
    ):
        raise ValueError("Invalid model or feed")
    versions = [p._version for p in net.parameters()]
    before = read.ordinary(net, tok)
    start = perf_counter()
    meta, data = evaluate(net, tok, name, x)
    seconds = perf_counter() - start
    if (
        not torch.equal(before, read.ordinary(net, tok))
        or len(before) != 6
        or [p._version for p in net.parameters()] != versions
    ):
        raise ArithmeticError("Changed model")
    io.save(
        dest,
        {
            **meta,
            "seconds": seconds,
            "source": source,
            "registration": registration,
            "run": n,
            "revision": rev,
            "name": name,
            "ordinary": [6, 0],
            "mapped": mapped,
            "layout": "logitsTail: observed bit 0,1,0; orientation; joint/off/role/event; notice; option order; output token. jointState uses positive orientation.",
        },
        data,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))
