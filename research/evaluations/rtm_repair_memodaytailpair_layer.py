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


def capture(net, tok, bank, gemma):
    import rtm_repair_memodayfocusgem_train as gem
    import rtm_repair_memodayfocuspair_train as qwen
    from rtm_repair_memodayfocusgpu_measure import exclusive
    from rtm_repair_memodaypacked_layer import GENERAL

    block = net.model.language_model.layers[16]
    from rtm_repair_memodaytwinnative_layer import controls

    rng = np.random.default_rng(948701)
    order = np.stack([rng.permutation(27) for _ in range(16)])
    ns = np.empty((16, 9, 3, 3), np.int64)
    h, shifted = [], []
    neutral, unchanged = 0.0, 0.0
    x, z, errors, lengths = [], [], [], []
    for i, row in enumerate(order):
        ids, positions = setup(tok, bank, i)
        lengths.append([int(positions[1].sum()) + 32, ids.numel()])
        error, a, b = controls(
            net, block, gemma, ids, positions, gem if gemma else qwen
        )
        x.append(a.cpu().numpy())
        z.append(b.cpu().numpy())
        errors.append(error.cpu().numpy())
        if i == 0:
            for arm in (0, 1, 2):
                terminal(net, block, gemma, ids, positions, arm, 3)
        # Retain only paired means and the control endpoints after verifying all repeats.
        captured = np.empty((9, 3, *a.shape), np.float32)
        del a, b, error
        for entry in row:
            level, arm = divmod(int(entry), 3)
            pair, ns[i, level, arm] = timed(
                terminal, net, block, gemma, ids, positions, arm, level
            )
            captured[level, arm] = pair.cpu().numpy()
            del pair
        off = captured[0, 2]
        unchanged = max(unchanged, float(np.max(np.abs(captured[:, 2] - off))))
        neutral = max(neutral, float(np.max(np.abs(captured[4, :2] - off))))
        h.append(off.copy())
        shifted.append(captured[:, :2].mean(2))
        del off, captured
        if i % 4 == 3:
            print("Contexts", i + 1, flush=True)
            exclusive()
    unbound = []
    for text, _, _ in GENERAL:
        ids = torch.tensor(
            [tok(text, add_special_tokens=True).input_ids], device="cuda"
        )
        kwargs = {"input_ids": ids, "use_cache": False, "logits_to_keep": 1}
        base = net(**kwargs).logits[0, -1]
        with shift(block, gemma, None, 0, 8):
            same = net(**kwargs).logits[0, -1]
        unbound.append(
            torch.stack([(base - same).abs().max(), base.argmax(), same.argmax()])
            .cpu()
            .numpy()
        )
    return {
        "h": np.stack(h, axis=1).reshape(2, 64, 4, -1),
        "shifted": np.stack(shifted, axis=2).swapaxes(0, 1).reshape(2, 9, 64, 4, -1),
        "neutral": np.asarray(neutral),
        "unchanged": np.asarray(unchanged),
        "lengths": np.array(lengths),
        "order": order,
        "ns": ns,
        "errors": np.stack(errors),
        "unbound": np.stack(unbound),
        "x": np.stack(x, axis=1).reshape(2, 64, 4, -1),
        "z": np.stack(z, axis=1).reshape(2, 64, 4, -1),
    }
