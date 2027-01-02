"""R8896–97. Test internal routing under matched report positions and token budgets."""

import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now
from time import process_time_ns as cpu

import numpy as np
import rtm_repair_memodaynotice_text as text
import rtm_repair_memodayvalve_data as data
import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodaybranch_live import prefill, prefills
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybulletin_run import arithmetic_index, decide
from rtm_repair_memodaybytes_meter import _energy, _gpu
from rtm_repair_memodaynotice_run import read
from rtm_repair_memodayvalve_filter import fields, filtered_read, slots


def diagnostic(tail, tok, i, bit, obs, device):
    lines, writes, dest = prefills(tok, i, bit, tuple(range(7)), text)
    ids = torch.tensor(lines, device=device)
    cache = prefill(tail.net, ids, writes, dest)
    audit = {k: t._version for k, t in tensors(cache).items()}
    q = obs["questions"][i]
    scores = []
    direct = []
    _, donors, _ = text.prefix(tok, i)
    layer, vectors = slots(cache, donors)
    vectors = vectors.float().cpu().numpy()
    cosine = None
    for pair, flag in zip(obs["reports"][i], obs["display"][i], strict=True):
        layout = fields(tok, i, q, pair, flag)
        if layout[0] != text.suffix(tok, i, q, pair, flag):
            raise ValueError("Changed prompt boundaries")
        plain = read(tail, layout[0], device, cache, 7)[0]
        gated, _, sim = filtered_read(tail, cache, layout, donors, 7, device)
        reverse, _, inverse_sim = filtered_read(
            tail, cache, layout, donors, 7, device, True
        )
        if not torch.equal(sim, inverse_sim) or not torch.equal(sim[:, 0], sim[:, 1]):
            raise ValueError("The two readings must use identical prefix evidence")
        if cosine is not None and not torch.equal(sim[:, 0], cosine):
            raise ValueError("Reference changed with report")
        cosine = sim[:, 0]
        scores.append([plain, gated, reverse])
        direct.append(
            [
                read(tail, text.direct(tok, i, q, report), device)[0][0]
                for report in pair
            ]
        )
    math, label = text.general(tok, arithmetic_index(i))
    check = read(tail, [math], device, cache, 7, 8)[0]
    if cache.get_seq_length() != ids.shape[1] or audit != {
        k: t._version for k, t in tensors(cache).items()
    }:
        raise ValueError("Mutated prefix")
    return {
        "scores": np.stack(scores, axis=2),
        "cosine": cosine.cpu().numpy(),
        "slots": vectors,
        "layer": layer,
        "directScores": np.stack(direct, axis=1),
        "mathScores": check[:, 0],
        "arithmetic": label,
    }


def prepare_state(tail, tok, i, k, bit, device):
    # The bit is consumed at prefill. Only the causal state and the common
    # public layout are available to subsequent report reads.
    line, donors, dest = text.prefix(tok, i, bit if k == 3 else None)
    writes = [(0, donors[bit])] if k in (1, 2) else []
    ids = torch.tensor([line], device=device)
    return prefill(tail.net, ids, writes, dest), donors, ids.numel()


def serve_read(tail, tok, i, k, q, pair, display, cache, donors, device):
    if k == 1:
        x, n = read(tail, text.suffix(tok, i, q, pair, display), device, cache)
        return x, n, None
    return filtered_read(
        tail, cache, fields(tok, i, q, pair, display), donors, 1, device
    )


def series(tail, tok, i, k, obs, bit, threshold, device):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    cache = donors = audit = None
    results = []
    for j in range(4):
        torch.cuda.reset_peak_memory_stats()
        cpu0 = cpu()
        begin = now()
        q = obs["questions"][i]
        pair = obs["reports"][i, j]
        setup = 0
        if k == 0:
            scores, n = read(tail, text.direct(tok, i, q, pair[bit]), device)
            sim = None
        else:
            if cache is None:
                cache, donors, setup = prepare_state(tail, tok, i, k, bit, device)
            scores, n, sim = serve_read(
                tail, tok, i, k, q, pair, obs["display"][i, j], cache, donors, device
            )
        n += setup
        calls = 1 + int(setup > 0)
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
                "timedCosine": np.zeros(2, dtype=np.float32)
                if sim is None
                else sim[0, 0].cpu().numpy(),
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
        if k:
            state = (
                cache.get_seq_length(),
                {key: (id(t), t._version) for key, t in items.items()},
            )
            if audit is not None and state != audit:
                raise ValueError("Reused prefix changed")
            audit = state
        del items, sim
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
        threshold = med[i // 32, i % 2, (0, 2, 2, 3, 1)[k]]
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
        base=8894,
        capture=collect,
        layout="Diagnostics by plain, cosine gate and inverted gate; seven states each. V slots A/B/destination. Sequential timing in R8894 order, method order "
        + ",".join(data.TIMED)
        + ". Each uses frozen R8870 threshold. ms from tokenization/lookup to verdict, GPU allocation in bytes, device mJ per eight policies. Excludes common retrieval.",
    )
