"""R8765–66. One prefix, four independent outputs, serial or co-arriving."""

import sys
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from time import perf_counter_ns as now
from time import process_time_ns as cpu

import numpy as np
import rtm_repair_memodayserve_data as data
import rtm_repair_memodaytransfer_text as text
import torch
from rtm_prefix_cache import tensors
from rtm_repair_memodaybranch_live import prefill
from rtm_repair_memodaybranch_run import run
from rtm_repair_memodaybytes_meter import _energy, _gpu

REPEATS = 512


def direct(pairs, bit, batch):
    """CPU microbenchmark. Include collecting outputs and reading the clock."""
    deltas = []
    started = cpu()
    for _ in range(REPEATS):
        begin = now()
        if batch:
            pred = pairs[:, bit].copy()
            stamps = [now()] * 4
        else:
            pred = np.empty(4, dtype=np.int64)
            stamps = []
            for j in range(4):
                pred[j] = pairs[j, bit]
                stamps.append(now())
        deltas.append([s - begin for s in stamps])
    elapsed = cpu() - started
    # CPU accounting includes sampling overhead. The wall path ends at output.
    return pred, np.mean(deltas, axis=0) / 1e6, elapsed / (1e6 * REPEATS)


def prepare(tail, tok, i, bit, arm, device):
    selected = (0, 1) if arm >= 4 else (bit,)
    if arm in (3, 5):
        lines = [text.prefix(tok, i, b)[0] for b in selected]
        dest = len(lines[0]) - 1
        writes = []
    else:
        line, donors, dest = text.prefix(tok, i)
        lines = [line] * len(selected)
        writes = [] if arm == 1 else [(r, donors[b]) for r, b in enumerate(selected)]
    ids = torch.tensor(lines, device=device)
    return prefill(tail.net, ids, writes, dest), ids.numel()


def fork(cache, width):
    # Transformers' native batch expansion can omit linear recurrent state.
    # Replace all KV, conv and recurrent tensors in the same deepcopy pass.
    if width == 1:
        return deepcopy(cache)
    memo = {id(t): t.repeat_interleave(width, dim=0) for t in tensors(cache).values()}
    return deepcopy(cache, memo)


def respond(tail, tok, i, cache, pairs, start, bit, branches, device, *, prompts=text):
    lines = [prompts.suffix(tok, i, start + j, pair) for j, pair in enumerate(pairs)]
    ids = torch.tensor(lines * branches, device=device)
    branch = fork(cache, len(lines))
    out = tail.net(
        input_ids=ids, past_key_values=branch, use_cache=True, logits_to_keep=1
    )
    logits = out.logits[:, -1].index_select(1, tail.ids).float().cpu().numpy()
    scores = logits.reshape(branches, len(lines), 8).transpose(1, 0, 2)
    read = (
        scores[:, 0]
        if branches == 1
        else scores[:, bit].astype(np.float64) - scores[:, 1 - bit]
    )
    offered = np.sort(pairs, axis=1)
    idx = np.take_along_axis(read, offered, axis=1).argmax(axis=1)
    pred = offered[np.arange(len(lines)), idx]
    return (
        pred,
        scores,
        ids.numel(),
        out.past_key_values.get_seq_length() - ids.shape[-1],
    )


def policy(
    tail, tok, i, bit, pairs, arm, batch, device, *, prepare_fn=prepare, prompts=text
):
    """No timing of score diagnostics or cache byte accounting."""
    scores = np.zeros((4, 2, 8), dtype=np.float32)
    logical = storage = tokens = calls = peak = base = reserved = 0
    if arm == 0:
        pred, completed, cost = direct(pairs, bit, batch)
    else:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        width = 4 if batch else 1
        branches = 2 if arm >= 4 else 1
        cpu0 = cpu()
        begin = now()
        cache, used = prepare_fn(tail, tok, i, bit, arm, device)
        pred = np.empty(4, dtype=np.int64)
        rows = []
        stamps = []
        for j in range(0, 4, width):
            row = respond(
                tail,
                tok,
                i,
                cache,
                pairs[j : j + width],
                j,
                bit,
                branches,
                device,
                prompts=prompts,
            )
            pred[j : j + width] = row[0]
            torch.cuda.synchronize()
            stamps.extend([now()] * width)
            rows.append(row)
        cost = (cpu() - cpu0) / 1e6
        completed = (np.asarray(stamps) - begin) / 1e6
        peak = torch.cuda.max_memory_allocated() - base
        reserved = torch.cuda.max_memory_reserved()
        items = tensors(cache)
        logical = sum(t.numel() * t.element_size() for t in items.values())
        storage = sum(
            {
                t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                for t in items.values()
            }.values()
        )
        calls = 1 + len(rows)
        tokens = used + sum(row[2] for row in rows)
        scores[:, :branches] = np.concatenate([row[1] for row in rows])
        if (
            any(row[3] * branches != used for row in rows)
            or cache.get_seq_length() * branches != used
        ):
            raise ValueError("Prefix changed across reservations")
    return {
        "pred": pred,
        "scores": scores,
        "cpuMs": cost,
        "completedMs": completed,
        "wallMs": completed[-1],
        "peakExtra": peak,
        "baseBytes": base,
        "reserved": reserved,
        "cacheBytes": logical,
        "storageBytes": storage,
        "tokens": tokens,
        "forwards": calls,
    }


@torch.no_grad()
def collect(name, tail, tok, obs, ep, device):
    if device != "cuda":
        raise ValueError("This capture needs a CUDA device")

    def measure(k, i):
        return policy(
            tail, tok, i, int(ep["choice"][i]), obs["future"][i], k % 6, k // 6, device
        )

    for k in range(12):
        measure(k, 0)
    raw = [[None] * 64 for _ in range(12)]
    mj = np.full((12, 8, 2), -1, dtype=np.int64)
    with ExitStack() as stack:
        cuda, meter = _gpu(stack)
        for block, order in enumerate(ep["order"].tolist()):
            for k in order:
                cuda.synchronize()
                if k % 6:
                    mj[k, block, 0] = _energy(meter)
                for i in range(block * 8, block * 8 + 8):
                    raw[k][i] = measure(k, i)
                cuda.synchronize()
                if k % 6:
                    mj[k, block, 1] = _energy(meter)
            print("served", name, block, flush=True)
    return {
        "mJ": mj.reshape(2, 6, 8, 2),
        "order": ep["order"],
        "directRepeats": np.array(REPEATS),
        **{
            key: np.asarray([[r[key] for r in group] for group in raw]).reshape(
                2, 6, 64, *np.shape(sample)
            )
            for key, sample in raw[0][0].items()
        },
    }


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8763,
        capture=collect,
        layout="Sequential/batch x method x policy. Four replies, two source slots, eight scores. Single methods occupy slot zero. Timers end at CPU answers. Model allocations in bytes. Device energy mJ brackets groups of eight policies including diagnostics. CPU index uses repeat means.",
    )
