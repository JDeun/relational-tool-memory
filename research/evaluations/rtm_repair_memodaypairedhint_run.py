"""R8957–58. Apply a verified question-specific offset to one hidden row."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaypairedhint_data as data
import rtm_repair_memodaythin_layer as layer
import torch
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybudgetexit_run import single
from rtm_repair_memodaybytes_meter import _energy, _gpu


def relation(mid, final, heads, lang):
    m = heads[0](mid, lang)
    f = heads[1](final, lang)
    gate = (m[0] > m[1]) & (f[0] > f[1])
    vector = (mid.mean(0) - heads[0].mean[lang]) * gate
    return gate, vector


def edited(net, ids, device, bank, slot):
    if slot not in (0, 1) or bank.ndim != 2 or bank.shape[0] != 2:
        raise ValueError("Two addresses required")
    at = layer.depth(net)[1]
    seen = []

    def update(module, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        if x.shape[:2] != (1, len(ids)):
            raise ValueError("Expected one unpadded report")
        out = x.clone()
        out[0, -1] = (x[0, -1].float() - 0.5 * bank[slot]).to(x.dtype)
        seen.append(True)
        if args:
            return (out, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": out}

    block = net.model.language_model.layers[at]
    with block.register_forward_pre_hook(update, with_kwargs=True):
        h, _, tokens = layer.early(net, [ids], device)
    if len(seen) != 1:
        raise ValueError("Expected one intervention")
    return h, tokens


def reference(tail, tok, heads, obs, i, device):
    ids = [layer.prompt(tok, i, obs["questions"][i], r) for r in obs["refs"][i]]
    middle = []
    h, _, tokens = layer.early(tail.net, ids, device, observer=middle.append)
    (mid,) = middle
    g, v = relation(mid, h, heads, i % 2)
    return {
        "mid": mid,
        "final": h,
        "gate": g,
        "vector": v,
        "late": heads[1](h, i % 2).mean(),
    }, tokens


def prepare(tail, tok, heads, obs, device):
    reference(tail, tok, heads, obs, 0, device)
    times = []
    rows = []
    tokens = []
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        cuda.synchronize()
        base = cuda.memory_allocated()
        cuda.reset_peak_memory_stats()
        before = _energy(meter)
        for i in range(64):
            start = now()
            row, n = reference(tail, tok, heads, obs, i, device)
            rows.append(row)
            tokens.append(n)
            if i == 63:
                refs = {k: torch.stack([a[k] for a in rows]) for k in row}
                del rows, row
            cuda.synchronize()
            times.append((now() - start) / 1e6)
        end = _energy(meter)
        peak = cuda.max_memory_allocated() - base
    return (
        refs,
        base,
        {
            "setupMs": np.array(times),
            "setupTokens": np.array(tokens),
            "setupMJ": np.array([before, end]),
            "setupPeak": np.array(peak),
        },
    )


def bank_for(refs, i, k):
    bank = refs["vector"][[i, i + 32]]
    if k == 4:
        bank.zero_()
    if k == 5:
        bank = bank.flip(0)
    return bank


def predict(tail, tok, heads, obs, ep, refs, i, j, k, device, memory=None, bank=None):
    if k in (3, 4, 5):
        p = float(memory(i // 32).item())
    else:
        p = layer.experience(ep, i, 3)
    if k in (0, 6):
        score, _, early, n = single(tail, tok, heads, obs, i, j, device, p, k == 6)
        return score, p, n, early
    line = layer.prompt(tok, i, obs["questions"][i], obs["reports"][i, j, int(p > 0.5)])
    head = heads[1]
    lang = i % 2
    if k in (1, 2):
        h, _, n = layer.early(tail.net, [line], device)
        plain = head(h, lang)[0]
        if k == 1:
            candidate = plain - 0.5 * refs["late"][i]
        else:
            d = (((refs["final"][i] - h) / head.scale[lang]) ** 2).sum(-1)
            candidate = d[1] - d[0]
        verdict = torch.where(refs["gate"][i], candidate, plain)
    else:
        h, n = edited(tail.net, line, device, bank, i // 32)
        verdict = head(h, lang)[0]
    return float(verdict.item()), p, n, 0


def series(tail, tok, heads, obs, ep, refs, i, k, device, base):
    torch.cuda.synchronize()
    start_memory = base if k in range(1, 6) else torch.cuda.memory_allocated()
    memory = bank = None
    rows = []
    for policy in (i, i + 32):
        for j in range(4):
            torch.cuda.reset_peak_memory_stats()
            start = now()
            if k in (3, 4, 5) and bank is None:
                bank = bank_for(refs, i, k)
                memory = layer.remember(tail, tok, obs, ep, i, 3)
            score, p, n, early = predict(
                tail, tok, heads, obs, ep, refs, policy, j, k, device, memory, bank
            )
            yes = int(score > 0)
            torch.cuda.synchronize()
            elapsed = (now() - start) / 1e6
            rows.append(
                {
                    "score": score,
                    "pred": yes,
                    "wallMs": elapsed,
                    "tokens": n,
                    "peakExtra": torch.cuda.max_memory_allocated() - start_memory,
                    "probability": p,
                    "early": early,
                }
            )
    return {k: np.array([r[k] for r in rows]).reshape(2, 4) for k in rows[0]}


def intervene(tail, tok, heads, obs, ep, refs, i, device):
    memory = layer.remember(tail, tok, obs, ep, i, 3)
    bank = bank_for(refs, i, 3)
    saved = bank.clone()
    scores = np.empty((3, 2))
    for step in range(3):
        bank.copy_(saved)
        if step < 2:
            bank[step].neg_()
        for slot, policy in enumerate((i, i + 32)):
            row = 2 if step == 2 else int(slot != step)
            scores[row, slot] = predict(
                tail, tok, heads, obs, ep, refs, policy, 0, 3, device, memory, bank
            )[0]
    if not torch.equal(bank, saved):
        raise ValueError("Residual after restoration")
    return scores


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
    refs, base, setup = prepare(tail, tok, heads, obs, device)
    print("references", name, flush=True)

    def batch(i, k):
        return series(tail, tok, heads, obs, ep, refs, i, k, device, base)

    for k in range(7):
        batch(0, k)
    raw = [[None] * 32 for _ in range(7)]
    mj = np.full((7, 8, 2), -1, dtype=np.int64)
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        for block, order in enumerate(ep["order"].tolist()):
            for k in order:
                cuda.synchronize()
                mj[k, block, 0] = _energy(meter)
                for i in range(4 * block, 4 * block + 4):
                    raw[k][i] = batch(i, k)
                cuda.synchronize()
                mj[k, block, 1] = _energy(meter)
            print("served", name, block + 1, flush=True)
    values = {
        k: np.asarray([[r[k] for r in path] for path in raw])
        .swapaxes(1, 2)
        .reshape(7, 64, 4)
        for k in raw[0][0]
    }
    diag = np.stack(
        [intervene(tail, tok, heads, obs, ep, refs, i, device) for i in range(32)]
    )
    return (
        values
        | setup
        | {k: v.cpu().numpy() for k, v in refs.items()}
        | {
            "mJ": mj,
            "order": ep["order"],
            "diagnostic": diag.transpose(1, 2, 0).reshape(3, 64),
            "depth": np.array(layer.depth(tail.net)),
        }
    )


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8955,
        capture=collect,
        block=lambda net: layer.depth(net)[1],
        layout="Seven paths with request ms, device mJ and incremental bytes. Reference state included in peak for paths 1 to 5 only. Diagnostics on first request: own reversal, other reversal, restored.",
    )
