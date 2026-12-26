"""R9009-10. Measure reference setup with paired and wider batches and charge actual reuse."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaypacked_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybudgetexit_run import single
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaypacked_layer import Offset, general


def prepare(net, tok, heads, obs, device, width):
    chunks = []
    tokens = 0
    for start in range(0, 64, width):
        indices = range(start, start + width)
        ids = [
            layer.prompt(tok, i, obs["questions"][i], s)
            for i in indices
            for s in obs["refs"][i]
        ]
        middle = []
        h, _, n = layer.early(net, ids, device, observer=middle.append)
        (m,) = middle
        # One readout per language, in the original row order.
        scored = []
        for head, states in zip(heads, (m, h), strict=True):
            x = states.reshape(width, 2, -1)
            lang = torch.arange(start, start + width, device=device) % 2
            z = (x - head.mean[lang, None]) / head.scale[lang, None]
            scored.append((z * head.coef[lang, None]).sum(-1))
        chunks.append(torch.stack(scored, 1))
        tokens += n
    scores = torch.cat(chunks)
    return Offset(heads[1], scores), scores, tokens


def reference_runs(net, tok, heads, obs, ep, device, cuda, meter):
    for width in (1, 8):
        prepare(net, tok, heads, obs, device, width)
    cuda.synchronize()
    rows = [[None] * 5 for _ in range(2)]
    for r, order in enumerate(ep["setupOrder"].tolist()):
        for k in order:
            cuda.synchronize()
            base = cuda.memory_allocated()
            cuda.reset_peak_memory_stats()
            e = _energy(meter)
            tic = now()
            bank, scores, n = prepare(net, tok, heads, obs, device, (1, 8)[k])
            cuda.synchronize()
            ms = (now() - tic) / 1e6
            end = _energy(meter)
            peak = cuda.max_memory_allocated() - base
            rows[k][r] = {
                "setupMs": ms,
                "setupMJ": [e, end],
                "setupPeak": peak,
                "setupTokens": n,
                "scores": scores.cpu().numpy(),
                "gate": bank.gate.cpu().numpy(),
                "shift": bank.shift.cpu().numpy(),
            }
            del bank, scores
        print("setup", r + 1, flush=True)
    out = {k: np.asarray([[v[k] for v in row] for row in rows]) for k in rows[0][0]}
    before = cuda.memory_allocated()
    bank = Offset(heads[1], torch.as_tensor(out["scores"][1, 0], device=device))
    cuda.synchronize()
    np.testing.assert_array_equal(bank.shift.cpu().numpy(), out["shift"][1, 0])
    return bank, before, out


class _Decided(Exception):
    pass


def hidden(net, ids, heads, bank, i, p, device, erase):
    at = layer.depth(net)[2] - 1
    mid = []
    wrote = []

    def inspect(h):
        s = float(heads[0](h, i % 2)[0].item())
        mid.append(s)
        if max(p, 1 - p) >= 0.7 and abs(s) >= 0.75:
            raise _Decided

    def edit(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        if h.shape[:2] != (1, len(ids)) or wrote:
            raise ValueError("Unexpected pre-readout row")
        wrote.append(True)
        out = h.clone()
        candidate = bank(h[0, -1], i)
        out[0, -1] = h[0, -1] if erase else candidate
        if args:
            return (out, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": out}

    block = net.model.language_model.layers[at]
    try:
        with block.register_forward_pre_hook(edit, with_kwargs=True):
            z, _, n = layer.early(net, [ids], device, observer=inspect)
    except _Decided:
        if wrote:
            raise ValueError("Premature edit")
        return mid[0], mid[0], 1, len(ids)
    if len(mid) != 1 or not wrote:
        raise ValueError("Missing intermediate hook")
    return float(heads[1](z, i % 2)[0].item()), mid[0], 0, n


def predict(tail, tok, heads, bank, obs, ep, device, k, w, i, j):
    p = float(ep["prob"][int(k >= 4), w, i])
    if abs(p - 0.5) <= 1e-12:
        p = 0.499999999999
    if k in (1, 3):
        ids = layer.prompt(
            tok, i, obs["questions"][i], obs["reports"][i, j, int(p > 0.5)]
        )
        return hidden(tail.net, ids, heads, bank, i, p, device, k == 3)
    score, mid, early, n = single(tail, tok, heads, obs, i, j, device, p, True)
    if k in (2, 5) and not early:
        score += float(bank.shift[i].item())
    return score, mid, early, n


def diagnostic(call, bank, early):
    pos = early.argmin(-1)
    scores = np.empty((3, 64))
    for i, j in enumerate(pos):
        for t, slot in enumerate((i, i ^ 32, None)):
            if slot is not None:
                bank.shift[slot].neg_()
            try:
                scores[t, i] = call(1, 0, i, int(j))[0]
            finally:
                if slot is not None:
                    bank.shift[slot].neg_()
    return {"positions": pos, "diagnostic": scores}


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
        bank, base, setup = reference_runs(
            tail.net, tok, heads, obs, ep, device, cuda, meter
        )

        def call(k, w, i, j):
            return predict(tail, tok, heads, bank, obs, ep, device, k, w, i, j)

        def batch(k, b):
            w, g = divmod(b, 8)
            start = base if k not in (0, 4) else cuda.memory_allocated()
            rows = []
            for i in range(g * 8, g * 8 + 8):
                for j in range(4):
                    cuda.reset_peak_memory_stats()
                    tic = now()
                    score, mid, early, n = call(k, w, i, j)
                    choice = int(score > 0)
                    cuda.synchronize()
                    ms = (now() - tic) / 1e6
                    peak = cuda.max_memory_allocated() - start
                    rows.append((choice, score, mid, early, n, ms, peak))
            return rows

        for k in range(6):
            batch(k, 0)
        blocks = [[None] * 32 for _ in range(6)]
        energy = np.empty((6, 32, 2), dtype=np.int64)
        for b, order in enumerate(ep["order"].tolist()):
            for k in order:
                cuda.synchronize()
                energy[k, b, 0] = _energy(meter)
                blocks[k][b] = batch(k, b)
                cuda.synchronize()
                energy[k, b, 1] = _energy(meter)
            print("served", name, b + 1, flush=True)
    labels = ("pred", "score", "mid", "early", "tokens", "wallMs", "peakExtra")
    matrix = np.asarray(blocks).reshape(6, 4, 64, 4, len(labels))
    values = {
        key: matrix[..., a].astype(
            np.int64 if key in ("pred", "early", "tokens", "peakExtra") else np.float64
        )
        for a, key in enumerate(labels)
    }
    diag = diagnostic(call, bank, values["early"][1, 0])
    return (
        values
        | setup
        | diag
        | {
            "mJ": energy,
            "order": ep["order"],
            "setupOrder": ep["setupOrder"],
            "general": general(tail.net, tok, bank, device),
            "depth": np.array(layer.depth(tail.net)),
        }
    )


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=9007,
        capture=collect,
        block=lambda net: layer.depth(net)[2] - 1,
        layout="Setup by batch size 2 and 16, five randomized repetitions. First 16-row bank fixed. Measured paths by environment, policy and report; wall ms, GPU cumulative mJ pairs, peak extra allocated bytes. No source or SQL cost. Signed offset before the last readout block or after readout. Independent general and restoration probes.",
    )
