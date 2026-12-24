"""Five fixed-layout paths, stopping each at its actual decision layer."""

import numpy as np
from rtm_repair_memodaytailpair_layer import Captured, setup, terminal, timed


def early(net, block, gemma, ids, pos, key):
    got = []

    def take(module, args, out=None):
        hidden = out if out is not None else args[0]
        if hidden.shape[:2] != ids.shape:
            raise ValueError("Truncated early hidden sequence")
        got.append(hidden[pos])
        raise Captured

    if key == "avgX":
        norm = (
            block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
        )
        handle = norm.register_forward_pre_hook(take)
    elif key == "avgZ":
        handle = (
            block.per_layer_input_gate.register_forward_pre_hook(take)
            if gemma
            else block.register_forward_hook(take)
        )
    else:
        raise ValueError("Bad exit")
    with handle:
        try:
            net(input_ids=ids, use_cache=False, logits_to_keep=0)
        except Captured:
            pass
    if len(got) != 1:
        raise RuntimeError("Missing early state")
    return got[0]


def decide(net, block, gemma, ids, pos, arm, tick, coeff):
    if arm in range(3):
        key = "tail"
        states = terminal(net, block, gemma, ids, pos, 0 if arm == 0 else 2, tick)
    elif arm in (3, 4):
        key = "avgX" if arm == 3 else "avgZ"
        states = early(net, block, gemma, ids, pos, key)
    else:
        raise ValueError("Bad arm")
    if arm in (0, 1):
        x = states.mean(0)
    else:
        p = tick / 8
        x = p * states[0] + (1 - p) * states[1]
    w, b, _ = coeff[key]
    return ((x.reshape(2, 2, 4, -1) * w).sum(-1) + b).flatten()


def capture(net, tok, gemma, bank, head, plan):
    import torch
    from rtm_repair_memodayconfidencecost_layer import _head
    from rtm_repair_memodayfocusgpu_measure import exclusive

    block = net.model.language_model.layers[16]
    coeff = {
        k: _head(head, k, head[k + "_w"].shape[-1], "cuda")
        for k in ("tail", "avgX", "avgZ")
    }
    times = np.empty((32, 5, 3), np.int64)
    base = np.empty((32, 5), np.int64)
    scores = np.empty((32, 5, 16), np.float32)
    lengths = []
    for site, row in enumerate(plan["order"]):
        ids, pos = setup(tok, bank, site % 16)
        lengths.append([int(pos[1].sum()) + 32, ids.numel()])
        tick = int(plan["tick"][site])
        if site == 0:
            for arm in range(5):
                decide(net, block, gemma, ids, pos, arm, tick, coeff)
        for a in row:
            arm = int(a)
            torch.cuda.synchronize()
            base[site, arm] = torch.cuda.memory_allocated()
            out, times[site, arm] = timed(
                decide, net, block, gemma, ids, pos, arm, tick, coeff
            )
            scores[site, arm] = out.cpu().numpy()
            del out
        if site % 4 == 3:
            exclusive()
            print("Sites", site + 1, flush=True)
    return dict(plan, ns=times, base=base, scores=scores, lengths=np.array(lengths))
