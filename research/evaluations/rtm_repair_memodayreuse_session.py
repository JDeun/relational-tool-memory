"""Measure one policy session, charging for encoding and precomputation."""

from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memodayanchor_names import normalize
from rtm_repair_memodayreuse_table import build, lookup


def minimal(tail, tokens):
    """Keep only the last hidden state needed by this direct model."""
    tail._guard()
    saved = {}
    name, module = ("final", tail.head) if tail.gemma else ("h", tail.block.mlp)

    def hook(_, args):
        if name in saved:
            raise ValueError("Repeated direct feature")
        saved[name] = args[0][:, -1].detach().clone()

    with module.register_forward_pre_hook(hook):
        tail._forward(tokens)
    if saved[name].shape != (len(tokens), tail.width):
        raise ValueError("Missing direct feature")
    return saved


def encode(tail, tok, roles, internal, device):
    lines = [list(tok(s, add_special_tokens=True).input_ids) for s in roles]
    rec = {}
    for rows, tokens in live._batches(lines, device):
        values = tail.collect(tokens) if internal else minimal(tail, tokens)
        for key, v in values.items():
            if key not in rec:
                rec[key] = v.new_empty((2, v.size(1)))
            rec[key].index_copy_(0, rows, v)
    return rec


def online(readers, rec, internal, pairs, device):
    n = len(pairs)
    if n != 1:
        rec = {k: v.repeat_interleave(n, 0) for k, v in rec.items()}
    pair = torch.as_tensor(pairs, device=device)
    return readers.decide(2 if internal else 0, (rec, pair)).cpu().numpy()


def start():
    return perf_counter_ns(), process_time_ns()


def elapsed(t):
    return (perf_counter_ns() - t[0]) * 1e-6, (process_time_ns() - t[1]) * 1e-6


def ask(front, roles, p, o, readers, rec, internal, table, device):
    marked, other, days = front.fetch([p], [o])
    if (marked[0], other[0]) != roles:
        raise ValueError("Changed policy needs a new session")
    if table is not None:
        return lookup(table, days)[0]
    return online(readers, rec, internal, days, device)[0]


def session(readers, tok, fronts, versions, p, orders, arm, device):
    internal = arm >= 2
    compiled = arm % 2 == 1
    times = np.empty((17, 2))
    pred = np.empty(15, dtype=np.int64)
    front = fronts[0]
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    t = start()
    roles = normalize(front.prompts[p], front.places[p])
    rec = encode(readers.tail, tok, roles, internal, device)
    torch.cuda.synchronize(device)
    times[0] = elapsed(t)
    t = start()
    table = None
    if compiled:
        table = build(readers, rec, internal)
        del rec
        rec = None
        torch.cuda.synchronize(device)
    times[1] = elapsed(t)
    for v, f in enumerate(fronts):
        for j, oid in enumerate(orders):
            i = 5 * v + j
            t = start()
            pred[i] = ask(f, roles, p, oid, readers, rec, internal, table, device)
            # Online decisions are returned via a blocking CUDA-to-CPU copy.
            # A table lookup touches no GPU state.
            times[2 + i] = elapsed(t)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    peaks = np.array([peak - baseline, peak], dtype=np.float64)
    # Check all candidate pairs in each version outside the timing window.
    if compiled:
        size = table.nbytes
        answers = np.stack([lookup(table, v) for v in versions])
    else:
        size = sum(v.nbytes for v in rec.values())
        answers = np.stack(
            [online(readers, rec, internal, v, device) for v in versions]
        )
    off = int(rec["logits"][0].argmax().item()) if arm == 2 else -1
    return times, peaks, pred, answers, size, off, table
