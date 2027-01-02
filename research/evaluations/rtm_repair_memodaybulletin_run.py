"""R8875–76. Transfer calibrated report decisions, time five sequential paths."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now
from time import process_time_ns as cpu

import numpy as np
import rtm_repair_memodaybulletin_data as data
import rtm_repair_memodaynotice_text as text
import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodaybranch_live import prefill, prefills
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaynotice_run import prepare, read


def arithmetic_index(i):
    """Pair EN/KO instructions with the same language control; use all 64."""
    return 8 * (2 * (i // 16) + i % 2) + (i // 2) % 8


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
    math, label = text.general(tok, arithmetic_index(i))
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


def decide(scores, threshold):
    a, b, c, d = scores.astype(np.float64).ravel()
    return int((a - b) - (c - d) > threshold)


def request(tail, tok, i, k, obs, bit, j, cache, memo, device):
    q = obs["questions"][i]
    pair = obs["reports"][i, j]
    if k < 2:
        report = pair[bit]
        key = (bit, q, report)
        if k == 1 and key in memo:
            return memo[key], 0, 0, None
        scores, n = read(tail, text.direct(tok, i, q, report), device)
        if k == 1:
            memo[key] = scores
        return scores, n, 1, None
    if k not in (2, 3, 4):
        raise ValueError("Unexpected method")
    lines = text.suffix(tok, i, q, pair, obs["display"][i, j])
    setup = 0
    if cache is None:
        kind = ("copy", "explicit", "off")[k - 2]
        cache, setup = prepare(tail, tok, i, bit, kind, False, device)
    scores, n = read(tail, lines, device, cache)
    return scores, n + setup, 1 + int(setup > 0), cache


def series(tail, tok, i, k, obs, bit, threshold, device):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    cache = None
    audit = None
    results = []
    memo = {}
    for j in range(4):
        torch.cuda.reset_peak_memory_stats()
        cpu0 = cpu()
        begin = now()
        scores, n, calls, cache = request(
            tail, tok, i, k, obs, bit, j, cache, memo, device
        )
        pred = decide(scores, threshold)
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
                "timedPred": pred,
                "timedScores": scores[0],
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

    med = ep["median"][data.MODELS.index(name)]

    def measure(k, i):
        threshold = med[i // 32, i % 2, (0, 0, 2, 3, 1)[k]]
        return series(tail, tok, i, k, obs, int(ep["choice"][i]), threshold, device)

    for k in range(5):
        measure(k, 0)
    raw = [[None] * 64 for _ in range(5)]
    mj = np.full((5, 8, 2), -1, dtype=np.int64)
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
        "diagnosticMJ": np.array([before, after]),
        **{key: np.stack([r[key] for r in rows]) for key in rows[0]},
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
        base=8873,
        capture=collect,
        layout="Counterfactual diagnostics as R8855; language-matched arithmetic. Sequential timing in R8873 order, method order "
        + ",".join(data.TIMED)
        + ". Each uses frozen R8870 threshold. Direct memo caches two-digit scores only within one policy on exact source, question and report. ms from tokenization/lookup to verdict, GPU allocation in bytes, device mJ per eight policies. Excludes common retrieval.",
    )
