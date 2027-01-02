"""Selective 17th FFN readout with a shared prefix and a final-depth reference."""

import numpy as np
import torch
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaytailcost_layer import early
from rtm_repair_memodaytailpair_layer import setup, terminal, timed
from rtm_repair_memodaytwinnative_layer import controls, shift, translate


def both(net, block, gemma, ids, pos, arm, level):
    """Capture the actual physical block output while continuing to the last layer."""
    saved = []

    def save(module, args, out=None):
        saved.append((args[0] if out is None else out)[pos])

    handle = (
        block.per_layer_input_gate.register_forward_pre_hook(save)
        if gemma
        else block.register_forward_hook(save)
    )
    with handle:
        h = terminal(net, block, gemma, ids, pos, arm, level)
    if len(saved) != 1:
        raise RuntimeError("Missing FFN output")
    return torch.stack([saved[0], h])


def compact(block, gemma, rows):
    """All operations between the selected residuals are independent across tokens."""
    norm = block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
    out = block.mlp(norm(rows))
    return rows + (block.post_feedforward_layernorm(out) if gemma else out)


def project(x, coeff, key):
    w, b, _ = coeff[key]
    return ((x.reshape(2, 2, 4, -1) * w).sum(-1) + b).flatten()


def decide(net, block, gemma, ids, pos, arm, tick, coeff):
    if arm == 1:
        # Charge the previous path for both full passes, but do not charge a third
        # pass just to recover the original prefix at its first answer position.
        norm = (
            block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
        )
        original = []

        def save(module, args):
            original.append(args[0][pos])

        with norm.register_forward_pre_hook(save):
            h = terminal(net, block, gemma, ids, pos, 2, 4)
        (x,) = original
        moved = terminal(net, block, gemma, ids, pos, 0, tick)
        delta = project(moved.mean(0), coeff, "tail") - project(
            h.mean(0), coeff, "tail"
        )
    else:
        x = early(net, block, gemma, ids, pos, "avgX")
        if arm == 0:
            moved = x + translate(x, tick)
            # One token-wise FFN call on 32 ordinary and 32 translated answers.
            ordinary, changed = compact(
                block, gemma, torch.cat((x, moved), dim=0)
            ).chunk(2)
            delta = project(changed.mean(0), coeff, "avgZ") - project(
                ordinary.mean(0), coeff, "avgZ"
            )
        elif arm in (3, 4, 5, 6):
            pair, key = (
                (x, "avgX") if arm in (3, 5) else (compact(block, gemma, x), "avgZ")
            )
            p = tick / 8
            mixed = project(p * pair[0] + (1 - p) * pair[1], coeff, key)
            if arm in (5, 6):
                return mixed
            delta = mixed - project(pair.mean(0), coeff, key)
        elif arm != 2:
            raise ValueError("Unexpected live route")
    fallback = project(x.mean(0), coeff, "avgX")
    if arm == 2:
        return fallback
    use = project((x[0] - x[1]).abs(), coeff, "relevant") > 0
    return torch.where(use & (tick != 4) & (delta != 0), delta, fallback)


def benchmark(net, tok, gemma, bank, head, plan):
    from rtm_repair_memodayconfidencecost_layer import _head

    block = net.model.language_model.layers[16]
    coeff = {
        k: _head(head, k, head[k + "_w"].shape[-1], "cuda")
        for k in ("tail", "avgX", "avgZ", "relevant")
    }
    times = np.empty((32, 7, 3), np.int64)
    base = np.empty((32, 7), np.int64)
    scores = np.empty((32, 7, 16), np.float32)
    lengths = []
    for site, row in enumerate(plan["order"]):
        ids, pos = setup(tok, bank, site % 16)
        lengths.append([int(pos[1].sum()) + 32, ids.numel()])
        tick = int(plan["tick"][site])
        if site == 0:
            for arm in range(7):
                decide(net, block, gemma, ids, pos, arm, 3, coeff)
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
    return dict(
        plan, ns=times, base=base, scores=scores, timedLengths=np.array(lengths)
    )


def capture(net, tok, bank, gemma):
    import rtm_repair_memodayfocusgem_train as gem
    import rtm_repair_memodayfocuspair_train as qwen
    from rtm_repair_memodaypacked_layer import GENERAL

    block = net.model.language_model.layers[16]
    x, z, h, shifted, lengths, errors = [], [], [], [], [], []
    neutral = 0.0
    compact_error = 0.0
    for i in range(16):
        ids, pos = setup(tok, bank, i)
        lengths.append([int(pos[1].sum()) + 32, ids.numel()])
        error, a, b = controls(net, block, gemma, ids, pos, gem if gemma else qwen)
        x.append(a.cpu().numpy())
        z.append(b.cpu().numpy())
        errors.append(error.cpu().numpy())
        off = both(net, block, gemma, ids, pos, 2, 4)
        if not torch.equal(b, off[0]):
            raise RuntimeError("Block output changed")
        h.append(off[1].cpu().numpy())
        means = []
        for tick in range(9):
            result = both(net, block, gemma, ids, pos, 0, tick)
            if tick == 4:
                neutral = max(neutral, float((result - off).abs().max()))
            fast = compact(block, gemma, torch.cat((a, a + translate(a, tick)), dim=0))
            compact_error = max(
                compact_error,
                float((fast - torch.cat((b, result[0]), dim=0)).abs().max()),
            )
            means.append(result.cpu().numpy().mean(1))
        shifted.append(np.stack(means))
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
        "x": np.stack(x, axis=1).reshape(2, 64, 4, -1),
        "z": np.stack(z, axis=1).reshape(2, 64, 4, -1),
        "h": np.stack(h, axis=1).reshape(2, 64, 4, -1),
        "shifted": np.stack(shifted, axis=2).swapaxes(0, 1).reshape(2, 9, 64, 4, -1),
        "neutral": np.asarray(neutral),
        "compactError": np.asarray(compact_error),
        "errors": np.stack(errors),
        "lengths": np.array(lengths),
        "unbound": np.stack(unbound),
    }
