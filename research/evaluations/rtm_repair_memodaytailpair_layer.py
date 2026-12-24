"""Capture the final hidden states at the same positions as the native readout."""

from time import perf_counter_ns, process_time_ns

import numpy as np
import torch
from rtm_repair_memodaytwinnative_layer import setup, shift


class Captured(Exception):
    """Stop before evaluating vocabulary logits."""


def terminal(net, block, gemma, ids, positions, arm, level):
    state = []

    def gather(module, args):
        if args[0].shape[:2] != ids.shape:
            raise ValueError("Truncated answer sequence")
        state.append(args[0][positions])
        raise Captured

    with (
        shift(block, gemma, positions, arm, level),
        net.get_output_embeddings().register_forward_pre_hook(gather),
    ):
        try:
            net(input_ids=ids, use_cache=False, logits_to_keep=0)
        except Captured:
            pass
    if len(state) != 1:
        raise RuntimeError("Missing terminal state")
    return state[0]


def timed(call, *args):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    cpu = process_time_ns()
    start = perf_counter_ns()
    states = call(*args)
    torch.cuda.synchronize()
    return states, (
        perf_counter_ns() - start,
        process_time_ns() - cpu,
        torch.cuda.max_memory_allocated() - base,
    )


def train(net, tok, bank, gemma):
    import rtm_repair_memodayfocusgem_train as gem
    import rtm_repair_memodayfocuspair_train as qwen

    block = net.model.language_model.layers[16]
    rows = {k: [] for k in "xzh"}
    ns, lengths = [], []
    for i in range(16):
        ids, pos = setup(tok, bank, i)
        lengths.append([int(pos[1].sum()) + 32, ids.numel()])
        h, cost = timed(terminal, net, block, gemma, ids, pos, 2, 4)
        ns.append(cost)
        rows["h"].append(h.cpu().numpy())
        x, z = (gem if gemma else qwen).through(net, ids)[-2:]
        for k, v in zip("xz", (x, z), strict=True):
            rows[k].append(v[pos].cpu().numpy())
        del v, x, z, h
    return {k: np.stack(v, axis=1).reshape(2, 64, 4, -1) for k, v in rows.items()} | {
        "lengths": np.array(lengths),
        "ns": np.array(ns),
    }
