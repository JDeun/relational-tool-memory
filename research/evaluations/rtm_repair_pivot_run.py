"""R6792/93. Conditional experience retrieval on frozen development backbones."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoints
import rtm_repair_pivot_data as src
import rtm_repair_pivot_reader as mod
import torch
from rtm_repair_relay_spans import masks

REG, io, PINS = src.REG, src.io, src.PINS


def balanced(z):
    return 0.5 * (z[::2] - z[1::2])


def controls(a, h, f):
    start = perf_counter()
    x, y = h.astype(float).sum(-1).transpose(4, 0, 1, 2, 3)
    sharp = np.tanh(2 * f)
    soft = np.tanh(f / 2)
    pure = np.stack(
        [
            (x - y + (x + y) * s[:, None, None, None]) * 0.5
            for s in (soft, sharp, np.sign(f))
        ]
    )
    first = perf_counter()
    u = np.repeat(x + y, 2, axis=0)
    d = np.repeat(x - y, 2, axis=0)
    gate = a["alpha"]
    grad = a["derivative"]
    left = a["empty"][:, 0].astype(float) - a["empty"][:, 1].astype(float)
    conditional = left[:, None, None, None] + 0.5 * (
        d * grad.sum(1)[:, None, None, None]
        + u * (grad * gate).sum(1)[:, None, None, None]
    )
    return np.concatenate((pure, balanced(conditional)[None])), np.array(
        [first - start, perf_counter() - first]
    )


@torch.no_grad()
def measure(reader, f, order, history, full):
    start = perf_counter()
    r, v, z = mod.prepare(reader, f, order)
    pre = perf_counter()
    logits, times = mod.read_bank(reader, r, v, history)
    elapsed = perf_counter() - pre
    b = len(order)

    def broadcast(name):
        return z[name][:, None, None].expand(b, 1, 64, 2)

    z["logits"] = torch.cat(
        (logits[:, :1], broadcast("off"), broadcast("empty"), logits[:, 1:]), 1
    ).reshape(b, 9, 2, 2, 16, 2)
    if full:
        values = mod.values(v, history[:, :1])[:, 0]
        checks = []
        for arm, shift, e, mass in (
            (1, torch.zeros_like(r), torch.zeros_like(values), "massBase"),
            (0, r, values, "massRead"),
            (8, r, values, "massRead"),
        ):
            if arm == 8:
                reader.live(
                    r,
                    mod.values(
                        v,
                        history[:, :1]
                        * history.new_tensor([-1, 1])[None, None, :, None],
                    )[:, 0],
                )
            y, w, _ = reader.live(shift, e)
            checks.append(
                torch.stack(
                    (
                        (y - z["logits"][:, arm, 0, 0, 0]).abs().amax(1),
                        (w - z[mass]).abs().flatten(1).amax(1),
                    ),
                    1,
                )
            )
        z["live"] = torch.stack(checks, 1)
    total = torch.cat(
        (torch.tensor([pre - start, elapsed], dtype=torch.float64), times)
    )
    return {k: x.detach().cpu().numpy() for k, x in z.items()}, total.numpy()


def finish(result, history, focus):
    direct, cost = controls(result, history, focus)
    raw = result["logits"].astype(float)
    internal = balanced(raw[..., 0] - raw[..., 1]).swapaxes(0, 1)
    result["margin"] = np.concatenate((internal, direct))
    result["logits"] = result["logits"].swapaxes(0, 1)
    return cost


LAYOUT = "Nine neural logits by display, condition, population, path, A/B. Thirteen balanced margins by ticket and path. Off omits both writes. Empty retains focus only. Fixed retains the focus write with equal memory weights. NoFirst removes the focus write. Live errors for off, internal, restored in logits and mass. Timing by batch is direction preparation, all bank operations, then read calls only for internal/noFirst/fixed/episode/relation/bad/restored. Direct seconds cover three algebraic controls together, then the conditional linear combination after gradient preparation."


def run(name, model, root, out):
    return execute(name, model, root, out, src, 6791, measure, finish, LAYOUT)


def execute(
    name,
    model,
    root,
    out,
    spec,
    source,
    evaluate,
    finalize,
    layout,
    *,
    reader_cls=mod.Pivot,
):
    tic = perf_counter()
    torch.set_num_threads(4)
    j = spec.MODELS.index(name)
    n = source + 1 + j
    dest = out / spec.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    path = root / spec.DEST.name
    data = io.load(path, PINS[source])
    ref = root / f"rtm-autoresearch-{6774 + j}-prefix-repair-cautious-{name}.json"
    if (
        io.sha(ref) != PINS[6774 + j]
        or json.loads(path.read_text())["registration"] != spec.REG
    ):
        raise ValueError("Reference archive changed")
    net, tok, rev, mapped = checkpoints.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != json.loads(ref.read_text())["revision"]
    ):
        raise ValueError("Checkpoint mismatch")
    versions = [p._version for p in net.parameters()]
    ids, prefix = checkpoints.alternatives(tok)
    history = data["history"][j]
    focus = data["focus"][j]
    result = {}
    timing = []
    seen = []
    for first, stop in ((0, 4), (4, 96)):
        for ix, tokens in checkpoints.batches(tok, data["prompt"][first:stop]):
            idx = np.array(ix) + first
            order = data["order"][idx]
            mask = masks(tok, data["prompt"][idx], order, tokens)
            reader = reader_cls(net, name, tokens, mask, ids)
            h = torch.from_numpy(history[idx // 2].reshape(len(idx), 64, 2, 2))
            rows, duration = evaluate(
                reader,
                torch.from_numpy(focus[idx // 2]),
                torch.from_numpy(order),
                h,
                first == 0,
            )
            for k, a in rows.items():
                if k not in result:
                    result[k] = np.empty(
                        (4 if k == "live" else 96, *a.shape[1:]), a.dtype
                    )
                result[k][idx] = a
            timing.append(duration)
            seen.extend(idx)
            print("read", len(seen), "/96", round(perf_counter() - tic, 2), flush=True)
    np.testing.assert_array_equal(np.sort(seen), np.arange(96))
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Weights changed")
    cost = finalize(result, history, focus)
    result["timing"] = np.stack(timing)
    result["directSeconds"] = cost
    if result["margin"].shape != (len(spec.ARMS), 48, 2, 2, 16) or any(
        not np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Invalid predictions")
    io.save(
        dest,
        {
            "run": n,
            "registration": spec.REG,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "sources": [PINS[6774 + j], PINS[source]],
            "seconds": perf_counter() - tic,
            "arms": spec.ARMS,
            "ids": ids,
            "prefix": prefix,
            "heads": reader.heads,
            "width": reader.width,
            "layout": layout,
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
