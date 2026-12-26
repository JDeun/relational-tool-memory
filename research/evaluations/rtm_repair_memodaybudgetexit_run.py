"""R8943–44. Use two independent tool memories before processing a single row."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaybudgetexit_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodayanchorread_run import response
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu


class _Decided(Exception):
    """Exit the current pass at the middle readout."""


def single(tail, tok, heads, obs, policy, j, device, p, adaptive):
    if not (0 <= p <= 1) or p == 0.5:
        raise ValueError("Expected a direction")
    chosen = obs["reports"][policy, j, int(p > 0.5)]
    ids = layer.prompt(tok, policy, obs["questions"][policy], chosen)
    mid = 0.0

    def inspect(rows):
        nonlocal mid
        mid = float(heads[0](rows, policy % 2)[0].item())
        if max(p, 1 - p) >= 0.7 and abs(mid) >= 0.75:
            raise _Decided

    try:
        h, _, tokens = layer.early(
            tail.net, [ids], device, observer=inspect if adaptive else None
        )
    except _Decided:
        return mid, mid, 1, len(ids)
    return float(heads[1](h, policy % 2)[0].item()), mid, 0, tokens


def serve(tail, tok, heads, obs, ep, i, k, device):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    internal = k in (1, 3, 4)
    memory = None
    rows = []
    for slot, policy in enumerate((i, i + 32)):
        for j in range(4):
            torch.cuda.reset_peak_memory_stats()
            start = now()
            if internal and memory is None:
                memory = layer.remember(tail, tok, obs, ep, i, 3)
            if k == 4:
                stats, tokens, h = response(
                    tail, tok, heads, obs, policy, j, 3, device, memory=memory
                )
                score, p = stats[:2]
                mid = 0.0
                early = 0
                del h
            else:
                p = (
                    float(memory(slot).item())
                    if internal
                    else layer.experience(ep, policy, 3)
                )
                score, mid, early, tokens = single(
                    tail, tok, heads, obs, policy, j, device, p, k in (2, 3)
                )
            yes = int(score > 0)
            torch.cuda.synchronize()
            elapsed = (now() - start) / 1e6
            rows.append(
                {
                    "score": score,
                    "mid": mid,
                    "early": early,
                    "pred": yes,
                    "probability": p,
                    "tokens": tokens,
                    "wallMs": elapsed,
                    "peakExtra": torch.cuda.max_memory_allocated() - base,
                    "stateBytes": 0
                    if memory is None
                    else memory.state.untyped_storage().nbytes(),
                }
            )
    return {key: np.array([r[key] for r in rows]).reshape(2, 4) for key in rows[0]}


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    if device != "cuda":
        raise ValueError("Expected a CUDA run")
    heads = []
    for prefix in ("mid", ""):
        heads.append(
            layer.Reader(
                {
                    k: obs[name + "_" + (prefix + k.title() if prefix else k)]
                    for k in ("mean", "scale", "coef")
                },
                device,
            )
        )

    def series(i, k):
        return serve(tail, tok, heads, obs, ep, i, k, device)

    for k in range(5):
        series(0, k)
    raw = [[None] * 32 for _ in range(5)]
    mj = np.full((5, 8, 2), -1, dtype=np.int64)
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        for b, order in enumerate(ep["order"].tolist()):
            for k in order:
                cuda.synchronize()
                mj[k, b, 0] = _energy(meter)
                for i in range(4 * b, 4 * b + 4):
                    raw[k][i] = series(i, k)
                cuda.synchronize()
                mj[k, b, 1] = _energy(meter)
            print("served", name, b + 1, flush=True)
    values = {
        key: np.asarray([[r[key] for r in path] for path in raw])
        .swapaxes(1, 2)
        .reshape(5, 64, 4)
        for key in raw[0][0]
    }
    return values | {
        "mJ": mj,
        "order": ep["order"],
        "depth": np.array(layer.depth(tail.net)),
    }


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8941,
        capture=collect,
        block=lambda net: layer.depth(net)[1],
        layout="5 paths x 64 policies x 4 requests. Synchronized request ms from source read including initial writes. Extra allocated bytes and device mJ by block. Mid only recorded for adaptive single-row paths. Tokens include padding.",
    )
