"""Physical FFN interventions and equivalent compact decision-time measurements."""

from contextlib import contextmanager

import numpy as np
import rtm_repair_memodaytailpair_data as pair
import rtm_repair_memodaywriter_data as m
import torch
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailcost_layer import early
from rtm_repair_memodaytailpair_layer import setup, timed
from rtm_repair_memodaywriter_core import (
    adjust,
    apply_ffn,
    coefficients,
    move,
    predict,
    read,
)


@contextmanager
def write(block, gemma, pos, s, head, weights):
    """Carry the same delta through both the FFN input and its residual connection."""
    if pos is None:
        yield
        return
    norm = block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
    post = block.post_feedforward_layernorm if gemma else block.mlp
    state = []

    def before(module, args):
        rows = args[0][pos]
        x = rows[:, None]
        residual = move(x, s, head, adjust(x, s, head, weights))[0, 0]
        state.append(residual)
        updated = args[0].clone()
        updated[pos] = rows + residual
        return (updated, *args[1:])

    def after(module, args, out):
        if len(state) != 1 or state[0] is None:
            raise RuntimeError("Missing or duplicate FFN read")
        updated = out.clone()
        updated[pos] = out[pos] + state.pop()
        state.append(None)
        return updated

    with norm.register_forward_pre_hook(before), post.register_forward_hook(after):
        yield
    if len(state) != 1 or state[0] is not None:
        raise RuntimeError("Missing FFN write")


def aligned(block, gemma, through, net, ids, pos, head, weights, levels):
    before, zfull = through(net, ids)[-2:]
    x, z = before[pos][:, None], zfull[pos][:, None]
    change = move(x, levels, head, adjust(x, levels, head, weights[0]))
    responses = []
    errors = []
    for i in range(9):
        with write(block, gemma, pos, levels[i : i + 1], head, weights[0]):
            actual = through(net, ids)[-1]
        compact = apply_ffn(block, gemma, x + change[i])
        diff = (actual - zfull).abs()
        diff[pos] = 0
        target = actual[pos]
        errors.append(torch.stack(((target - compact[:, 0]).abs().max(), diff.max())))
        responses.append(target.mean(0))
    changed = torch.stack(responses)
    neutral = (changed[4] - z[:, 0].mean(0)).abs().max()
    results = [predict(changed, head, "avgZ")]
    for arm in range(1, 8):
        value, _, rows = read(
            block, gemma, arm, x, z, levels, head, weights[{3: 1, 4: 2}.get(arm, 0)]
        )
        if arm == 1:
            fixed = rows[:, 0]
        results.append(value[:, 0])
    return {
        k: v.cpu().numpy()
        for k, v in {
            "x": x[:, 0],
            "z": z[:, 0],
            "change": change[:, 0],
            "moved": torch.stack((changed, fixed)),
            "pred": torch.stack(results),
            "errors": torch.stack(errors),
            "neutral": neutral,
        }.items()
    }


def decide(net, block, gemma, ids, pos, arm, s, head, weights):
    x = early(net, block, gemma, ids, pos, "avgX")[:, None]
    z = apply_ffn(block, gemma, x) if arm in (2, 4, 6, 7) else None
    pred, _, _ = read(
        block, gemma, arm, x, z, s, head, weights[{3: 1, 4: 2}.get(arm, 0)]
    )
    return pred[0, 0]


def benchmark(net, tok, block, gemma, bank, plan, levels, head, weights):
    times = np.empty((32, 8, 3), np.int64)
    base = np.empty((32, 8), np.int64)
    scores = np.empty((32, 8, 16), np.float32)
    lengths = []
    for site, order in enumerate(plan["order"]):
        ids, pos = setup(tok, bank, site % 16)
        lengths.append([int(pos[1].sum()) + 32, ids.numel()])
        if site == 0:
            for arm in range(8):
                decide(net, block, gemma, ids, pos, arm, levels[3:4], head, weights)
        tick = int(plan["tick"][site])
        s = levels[tick : tick + 1]
        for a in order:
            arm = int(a)
            torch.cuda.synchronize()
            base[site, arm] = torch.cuda.memory_allocated()
            result, times[site, arm] = timed(
                decide, net, block, gemma, ids, pos, arm, s, head, weights
            )
            scores[site, arm] = result.cpu().numpy()
            del result
        if site % 4 == 3:
            print("Sites", site + 1, flush=True)
            exclusive()
    return dict(
        plan, ns=times, base=base, scores=scores, timedLengths=np.array(lengths)
    )


def capture(net, tok, gemma):
    import rtm_repair_memodayfocusgem_train as gem
    import rtm_repair_memodayfocuspair_train as qwen
    from rtm_repair_memodaypacked_layer import GENERAL

    block = net.model.language_model.layers[16]
    i = int(gemma)
    bank = m.read(9550)
    head = coefficients(heads(pair.read(9486), i), "cuda")
    trained = m.read(9553 + i)
    weights = [
        [torch.from_numpy(trained[k][j]).cuda() for k in "ABVU"] for j in range(3)
    ]
    levels = torch.arange(-4.0, 5.0, device="cuda").reshape(9, 1, 1, 1) / 4
    groups, lengths = [], []
    for j in range(16):
        ids, pos = setup(tok, bank, j)
        lengths.append([int(pos[1].sum()) + 32, ids.numel()])
        groups.append(
            aligned(
                block,
                gemma,
                (gem if gemma else qwen).through,
                net,
                ids,
                pos,
                head,
                weights,
                levels,
            )
        )
        if j % 4 == 3:
            print("Contexts", j + 1, flush=True)
            exclusive()
    del ids, pos
    out = {}
    for name in ("x", "z", "moved", "change", "pred"):
        data = np.stack(
            [r[name] for r in groups], axis=2 if name in ("moved", "pred") else 1
        )
        if name != "pred":
            data = data.reshape(*data.shape[:-3], 64, 4, data.shape[-1])
        out[name] = data
    unbound = []
    for text, _, _ in GENERAL:
        tokens = torch.tensor(
            [tok(text, add_special_tokens=True).input_ids], device="cuda"
        )
        kwargs = {"input_ids": tokens, "use_cache": False, "logits_to_keep": 1}
        base = net(**kwargs).logits[0, -1]
        with write(block, gemma, None, levels[-1:], head, weights[0]):
            same = net(**kwargs).logits[0, -1]
        unbound.append(
            torch.stack([(base - same).abs().max(), base.argmax(), same.argmax()])
            .cpu()
            .numpy()
        )
    del tokens, base, same, kwargs
    out.update(
        lengths=np.array(lengths),
        errors=np.stack([g["errors"] for g in groups]),
        neutral=np.stack([g["neutral"] for g in groups]),
        unbound=np.stack(unbound),
    )
    out.update(
        benchmark(net, tok, block, gemma, bank, m.read(9552), levels, head, weights)
    )
    return out
