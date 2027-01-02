"""R8862–63. Four sequential requests with the same frozen source decision."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now
from time import process_time_ns as cpu

import numpy as np
import rtm_repair_memodaylifetime_data as data
import rtm_repair_memodaynotice_text as text
import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaynotice_run import decode, prepare, read


def fused(tail, tok, i, bit, lines, device):
    """Write the donor at the prefix boundary inside a single causal pass."""
    ids, donors, dest = text.prefix(tok, i)
    donor = donors[bit]
    layer = tail.net.model.language_model.layers[1]
    if (
        not 0 <= donor < dest == len(ids) - 1
        or layer._forward_pre_hooks
        or layer._forward_hooks
    ):
        raise ValueError("Invalid causal write")
    calls = 0

    def hook(module, args):
        nonlocal calls
        calls += 1
        h = args[0]
        if h.shape[:2] != (2, len(ids) + len(lines[0])):
            raise ValueError("Unexpected fused layout")
        x = h.clone()
        x[:, dest] = h[:, donor]
        return (x, *args[1:])

    # read releases the transient forward state. No cache crosses requests.
    with layer.register_forward_pre_hook(hook):
        scores, n = read(tail, [ids + line for line in lines], device)
    if calls != 1 or layer._forward_pre_hooks:
        raise ValueError("Missing or persistent write")
    return scores, n


def request(tail, tok, i, k, obs, bit, j, cache, device):
    q = obs["questions"][i]
    pair = obs["reports"][i, j]
    if k == 0:
        scores, n = read(tail, text.direct(tok, i, q, pair[bit]), device)
        return scores, n, 1, None
    lines = text.suffix(tok, i, q, pair, obs["display"][i, j])
    if k == 5:
        scores, n = fused(tail, tok, i, bit, lines, device)
        return scores, n, 1, None
    setup = 0
    if cache is None:
        kind = {1: "copy", 2: "copy", 3: "explicit", 4: "off"}[k]
        cache, setup = prepare(tail, tok, i, bit, kind, False, device)
    scores, n = read(tail, lines, device, cache)
    return scores, n + setup, 1 + int(setup > 0), cache


def series(tail, tok, i, k, obs, bit, sequence, device):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    cache = None
    audit = None
    results = []
    for j in sequence:
        torch.cuda.reset_peak_memory_stats()
        cpu0 = cpu()
        begin = now()
        scores, n, calls, cache = request(tail, tok, i, k, obs, bit, j, cache, device)
        pred = decode(scores)
        torch.cuda.synchronize()
        ms = (now() - begin) / 1e6
        cost = (cpu() - cpu0) / 1e6
        items = {} if cache is None else tensors(cache)
        logical = sum(t.numel() * t.element_size() for t in items.values())
        storage = sum(
            {
                t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                for t in items.values()
            }.values()
        )
        results.append(
            {
                "pred": pred,
                "scores": scores[0],
                "cpuMs": cost,
                "wallMs": ms,
                "peakExtra": torch.cuda.max_memory_allocated() - base,
                "baseBytes": base,
                "reserved": torch.cuda.max_memory_reserved(),
                "cacheBytes": logical,
                "storageBytes": storage,
                "tokens": n,
                "forwards": calls,
            }
        )
        if k in (2, 3, 4):
            state = (
                cache.get_seq_length(),
                {key: (id(t), t._version) for key, t in items.items()},
            )
            if audit is not None and state != audit:
                raise ValueError("Reused prefix changed")
            audit = state
        else:
            cache = None
        del items
    return {key: np.stack([r[key] for r in results]) for key in results[0]}


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    if device != "cuda":
        raise ValueError("Expected CUDA")

    def measure(k, i):
        return series(
            tail,
            tok,
            i,
            k,
            obs,
            int(ep["choice"][i]),
            ep["sequence"][i].tolist(),
            device,
        )

    for k in range(6):
        measure(k, 0)
    raw = [[None] * 64 for _ in range(6)]
    mj = np.full((6, 8, 2), -1, dtype=np.int64)
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        for block, order in enumerate(ep["order"].tolist()):
            for k in order:
                cuda.synchronize()
                mj[k, block, 0] = _energy(meter)
                for i in range(block * 8, block * 8 + 8):
                    raw[k][i] = measure(k, i)
                cuda.synchronize()
                mj[k, block, 1] = _energy(meter)
            print("served", name, block, flush=True)
    return {
        "mJ": mj,
        "order": ep["order"],
        "sequence": ep["sequence"],
        **{
            key: np.asarray([[row[key] for row in arm] for arm in raw])
            for key in raw[0][0]
        },
    }


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8860,
        capture=collect,
        layout="Six methods, 64 policies, four serial requests in execution order, two mappings and two digit logits. Tokenization through CPU verdict in ms including prefix construction when applicable. Bytes over policy baseline. GPU mJ per 8 policies includes instrumentation. Common retrieval excluded.",
    )
