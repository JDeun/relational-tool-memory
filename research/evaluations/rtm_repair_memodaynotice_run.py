"""R8855–56. Separate counterfactual diagnostics from one-request timing."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now
from time import process_time_ns as cpu

import numpy as np
import rtm_repair_memodaynotice_data as data
import rtm_repair_memodaynotice_text as text
import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodaybranch_live import prefill, prefills
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodayserve_run import fork


def prepare(tail, tok, i, choice, kind, pair, device):
    order = (choice, 1 - choice) if pair else (choice,)
    if kind == "explicit":
        lines = [text.prefix(tok, i, b)[0] for b in order]
        dest = len(lines[0]) - 1
        writes = []
    else:
        line, donors, dest = text.prefix(tok, i)
        lines = [line] * len(order)
        writes = (
            [] if kind == "off" else [(row, donors[b]) for row, b in enumerate(order)]
        )
    ids = torch.tensor(lines, device=device)
    return prefill(tail.net, ids, writes, dest), ids.numel()


def read(tail, lines, device, cache=None, rows=1, digits=2):
    ids = torch.tensor(lines * rows, device=device)
    out = tail.net(
        input_ids=ids,
        past_key_values=fork(cache, len(lines)) if cache is not None else None,
        use_cache=True,
        logits_to_keep=1,
    )
    expected = ids.shape[1] + (0 if cache is None else cache.get_seq_length())
    if out.past_key_values.get_seq_length() != expected:
        raise ValueError("Bad suffix consumption")
    logits = out.logits[:, -1].index_select(1, tail.ids[:digits]).float().cpu().numpy()
    return logits.reshape(rows, len(lines), digits), ids.numel()


def diagnostic(tail, tok, i, bit, obs, device):
    lines, writes, dest = prefills(tok, i, bit, tuple(range(7)), text)
    ids = torch.tensor(lines, device=device)
    cache = prefill(tail.net, ids, writes, dest)
    audit = {k: t._version for k, t in tensors(cache).items()}
    q = obs["questions"][i]
    scores = []
    direct = []
    seen = {}
    for pair, flag in zip(obs["reports"][i], obs["display"][i], strict=True):
        suffix = text.suffix(tok, i, q, pair, flag)
        scores.append(read(tail, suffix, device, cache, 7)[0])
        # Identical direct prompts within this question are evaluated once in
        # diagnostics only. The timed path always recomputes from raw text.
        for report in pair:
            if report not in seen:
                seen[report] = read(tail, text.direct(tok, i, q, report), device)[0][0]
        direct.append([seen[report] for report in pair])
    math, label = text.general(tok, i)
    check = read(tail, [math], device, cache, 7, 8)[0]
    if cache.get_seq_length() != ids.shape[1] or audit != {
        k: t._version for k, t in tensors(cache).items()
    }:
        raise ValueError("Mutated prefix")
    return {
        "scores": np.stack(scores, axis=1),
        "directScores": np.stack(direct, axis=1),
        "mathScores": check[:, 0],
        "arithmetic": label,
    }


def decode(scores):
    v = scores.astype(np.float64)
    m = (v[:, 0, 0] - v[:, 0, 1]) - (v[:, 1, 0] - v[:, 1, 1])
    return int((m[0] if len(m) == 1 else 2 * m[0] - m[1]) > 0)


def dispatch(tail, tok, i, k, obs, choice, device):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    cpu0 = cpu()
    start = now()
    q = obs["questions"][i]
    reports = obs["reports"][i, 0]
    if k == 0:
        cache = None
        used = 0
        rows = 1
        lines = text.direct(tok, i, q, reports[choice])
    else:
        pair = k >= 4
        rows = 1 + int(pair)
        kind = "off" if k == 1 else "explicit" if k in (3, 5) else "copy"
        cache, used = prepare(tail, tok, i, choice, kind, pair, device)
        lines = text.suffix(tok, i, q, reports, obs["display"][i, 0])
    scores, count = read(tail, lines, device, cache, rows)
    pred = decode(scores)
    torch.cuda.synchronize()
    elapsed = (now() - start) / 1e6
    cost = (cpu() - cpu0) / 1e6
    items = {} if cache is None else tensors(cache)
    logical = sum(t.numel() * t.element_size() for t in items.values())
    storage = sum(
        {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in items.values()
        }.values()
    )
    padded = np.zeros((2, 2, 2), dtype=scores.dtype)
    padded[:rows] = scores
    return {
        "pred": pred,
        "scores": padded,
        "cpuMs": cost,
        "wallMs": elapsed,
        "peakExtra": torch.cuda.max_memory_allocated() - base,
        "baseBytes": base,
        "reserved": torch.cuda.max_memory_reserved(),
        "cacheBytes": logical,
        "storageBytes": storage,
        "tokens": used + count,
        "forwards": 1 + int(k != 0),
    }


def serve(name, tail, tok, obs, ep, device):
    def measure(k, i):
        return dispatch(tail, tok, i, k, obs, int(ep["choice"][i]), device)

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
        **{
            {"scores": "timedScores", "pred": "timedPred"}.get(key, key): np.asarray(
                [[r[key] for r in group] for group in raw]
            )
            for key in raw[0][0]
        },
    }


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    if device != "cuda":
        raise ValueError("CUDA required")
    rows = []
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        cuda.synchronize()
        before = _energy(meter)
        for i in range(64):
            rows.append(diagnostic(tail, tok, i, int(ep["choice"][i]), obs, device))
            if i % 16 == 15:
                print("diagnostic", name, i + 1, flush=True)
        cuda.synchronize()
        after = _energy(meter)
    return (
        {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        | {"diagnosticMJ": np.array([before, after])}
        | serve(name, tail, tok, obs, ep, device)
    )


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8853,
        capture=collect,
        layout="Seven diagnostic states, direct on each distinct report. Timed first request only, two digit assignments, chosen slot zero, alternative slot one for boosted only. "
        + ",".join(data.TIMED)
        + ". Tokenization to CPU verdict in ms, device mJ per eight including instrumentation, bytes. Excludes common SQL and model loading.",
    )
