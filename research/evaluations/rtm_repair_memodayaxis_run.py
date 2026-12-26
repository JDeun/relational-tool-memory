"""R8993–94. One-row middle-layer edits and matched late controls on two source worlds."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodayaxis_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodayaxis_layer import Axis, general
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybudgetexit_run import single
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaypairedhint_run import reference


def initialize(tail, tok, heads, obs, device, cuda, meter):
    reference(tail, tok, heads, obs, 0, device)
    cuda.synchronize()
    base = cuda.memory_allocated()
    cuda.reset_peak_memory_stats()
    t = []
    tokens = []
    records = []
    start = _energy(meter)
    for i in range(64):
        tic = now()
        item, n = reference(tail, tok, heads, obs, i, device)
        records.append(item)
        tokens.append(n)
        if i == 63:
            refs = {
                k: torch.stack([v[k] for v in records]) for k in ("mid", "gate", "late")
            }
            axis = Axis(heads[0], refs).eval()
            late = refs["late"]
            del refs, records, item
        cuda.synchronize()
        t.append((now() - tic) / 1e6)
    end = _energy(meter)
    peak = cuda.max_memory_allocated() - base
    return (
        axis,
        late,
        base,
        {
            "setupMs": np.array(t),
            "setupTokens": np.array(tokens),
            "setupMJ": np.array([start, end]),
            "setupPeak": np.array(peak),
            "gate": axis.gate.cpu().numpy(),
            "late": late.cpu().numpy(),
        },
    )


class _Decided(Exception):
    pass


def intervene(net, heads, axis, late, ids, device, i, p, mode):
    block = net.model.language_model.layers[layer.depth(net)[1]]
    mid = []
    term = []

    def edit(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        if h.shape[:2] != (1, len(ids)) or mid:
            raise ValueError("Expected one complete row")
        score = float(heads[0](h[0, -1].float()[None], i % 2)[0].item())
        mid.append(score)
        if max(p, 1 - p) >= 0.7 and abs(score) >= 0.75:
            raise _Decided
        y, _, delta, q = axis(h[0, -1], i, mode)
        term.append((delta, q))
        out = h.clone()
        out[0, -1] = y
        if args:
            return (out, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": out}

    try:
        with block.register_forward_pre_hook(edit, with_kwargs=True):
            final, _, n = layer.early(net, [ids], device)
    except _Decided:
        return mid[0], mid[0], 1, len(ids), 0.0, 0.0
    (s,) = mid
    ((delta, q),) = term
    result = heads[1](final, i % 2)[0]
    if mode == "external":
        result = result + delta
    if mode == "late":
        result = result - 0.5 * axis.gate[i] * late[i]
    return float(result.item()), s, 0, n, delta, q


def predict(tail, tok, heads, axis, late, obs, ep, device, k, w, i, j):
    p = float(ep["prob"][int(k == 6), w, i])
    if abs(p - 0.5) <= 1e-12:
        p = 0.499999999999
    if k in (0, 6):
        return (*single(tail, tok, heads, obs, i, j, device, p, True), 0.0, 0.0)
    ids = layer.prompt(tok, i, obs["questions"][i], obs["reports"][i, j, int(p > 0.5)])
    return intervene(tail.net, heads, axis, late, ids, device, i, p, data.ARMS[k])


def diagnostic(predict_one, axis, early):
    scores = np.zeros((3, 64))
    js = np.argmin(early, axis=-1)
    for i, j in enumerate(js):
        for t, addr in enumerate((i, i ^ 32, None)):
            if addr is not None:
                axis.direction[addr].neg_()
            try:
                scores[t, i] = predict_one(1, 0, i, j)[0]
            finally:
                if addr is not None:
                    axis.direction[addr].neg_()
    return {"diagnostic": scores, "positions": js}


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    if device != "cuda":
        raise ValueError("Expected CUDA")
    heads = [
        layer.Reader(
            {
                k: obs[name + "_" + (prefix + k.title() if prefix else k)]
                for k in ("mean", "scale", "coef")
            },
            device,
        )
        for prefix in ("mid", "")
    ]
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        axis, late, base, setup = initialize(tail, tok, heads, obs, device, cuda, meter)
        print("prepared", name, flush=True)

        def call(k, w, i, j):
            return predict(tail, tok, heads, axis, late, obs, ep, device, k, w, i, j)

        def batch(k, b):
            w, g = divmod(b, 8)
            charged = base if k in range(1, 6) else cuda.memory_allocated()
            rows = []
            for i in range(g * 8, g * 8 + 8):
                for j in range(4):
                    cuda.reset_peak_memory_stats()
                    tic = now()
                    score, mid, early, n, delta, q = call(k, w, i, j)
                    choice = int(score > 0)
                    cuda.synchronize()
                    ms = (now() - tic) / 1e6
                    peak = cuda.max_memory_allocated() - charged
                    rows.append(
                        (choice, score, mid, early, n, ms, peak, float(delta), float(q))
                    )
            return rows

        for k in range(7):
            batch(k, 0)
        blocks = [[None] * 16 for _ in range(7)]
        energy = np.empty((7, 16, 2), dtype=np.int64)
        for b, order in enumerate(ep["order"].tolist()):
            for k in order:
                cuda.synchronize()
                energy[k, b, 0] = _energy(meter)
                blocks[k][b] = batch(k, b)
                cuda.synchronize()
                energy[k, b, 1] = _energy(meter)
            print("served", name, b + 1, flush=True)
    labels = (
        "pred",
        "score",
        "mid",
        "early",
        "tokens",
        "wallMs",
        "peakExtra",
        "delta",
        "q",
    )
    values = {
        key: np.asarray(blocks)[..., a]
        .reshape(7, 2, 64, 4)
        .astype(
            np.int64 if key in ("pred", "early", "tokens", "peakExtra") else np.float64
        )
        for a, key in enumerate(labels)
    }
    diag = diagnostic(call, axis, values["early"][1, 0])
    print("audited", name, flush=True)
    return (
        values
        | setup
        | diag
        | {
            "mJ": energy,
            "order": ep["order"],
            "general": general(tail.net, tok, axis, device),
            "depth": np.array(layer.depth(tail.net)),
        }
    )


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8991,
        capture=collect,
        block=lambda net: layer.depth(net)[1],
        layout="Path, environment, policy, report. Cached source choices. Half-layer edits or late corrections only after continuing. Milliseconds per report, extra bytes and GPU mJ counters per block, separate reference costs. Own/other/restored diagnostics and unrelated language controls excluded from serving time.",
    )
