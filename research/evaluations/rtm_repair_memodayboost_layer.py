"""Measure additional doubled changes on top of the frozen physical writer."""

import numpy as np
import rtm_repair_memodayboost_data as m
import rtm_repair_memodaytailpair_data as pair
import rtm_repair_memodaywriter_data as w
import torch
from rtm_repair_memodayboost_plan import plan
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailpair_layer import setup
from rtm_repair_memodaywriter_core import (
    adjust,
    apply_ffn,
    coefficients,
    move,
    predict,
    read,
)
from rtm_repair_memodaywriter_layer import aligned, benchmark, write


def double(block, gemma, through, net, ids, pos, head, weights, levels):
    # Confidence has already been collapsed to an endpoint. U is inactive.
    if levels.shape != (3, 1, 1, 1):
        raise ValueError("Three distinct signed strengths required")
    before, zfull = through(net, ids)[-2:]
    x, z = before[pos][:, None], zfull[pos][:, None]
    delta = move(x, levels, head, adjust(x, levels, head, weights[0]))
    changed = []
    err = []
    for k in range(3):
        with write(block, gemma, pos, levels[k : k + 1], head, weights[0]):
            actual = through(net, ids)[-1]
        residual = apply_ffn(block, gemma, x + delta[k])[:, 0]
        diff = (actual - zfull).abs()
        diff[pos] = 0
        err.append(torch.stack([(actual[pos] - residual).abs().max(), diff.max()]))
        changed.append(actual[pos].mean(0))
    changed = torch.stack(changed)
    pred = [predict(changed, head, "avgZ")]
    for arm in range(1, 8):
        value, _, rows = read(
            block, gemma, arm, x, z, levels, head, weights[{3: 1, 4: 2}.get(arm, 0)]
        )
        if arm == 1:
            plain = rows[:, 0]
        pred.append(value[:, 0])
    return {
        "delta": delta[:, 0].cpu().numpy(),
        "high": torch.stack((changed, plain)).cpu().numpy(),
        "boost": torch.stack(pred).cpu().numpy(),
        "highError": torch.stack(err).cpu().numpy(),
    }


def fixed(weights):
    return [(a, b, v, torch.zeros_like(u)) for a, b, v, u in weights]


def capture(net, tok, gemma):
    import rtm_repair_memodayfocusgem_train as gem
    import rtm_repair_memodayfocuspair_train as qwen
    from rtm_repair_memodaypacked_layer import GENERAL

    block = net.model.language_model.layers[16]
    i = int(gemma)
    bank = m.read(9570)
    head = coefficients(heads(pair.read(9486), i), "cuda")
    trained = w.read(9553 + i)
    weights = [
        [torch.from_numpy(trained[k][j]).cuda() for k in "ABVU"] for j in range(3)
    ]
    levels = torch.arange(-4.0, 5.0, device="cuda").reshape(9, 1, 1, 1) / 4
    frozen = fixed(weights)
    groups, lengths = [], []
    for j in range(16):
        ids, pos = setup(tok, bank, j)
        lengths.append([int(pos[1].sum()) + 32, ids.numel()])
        args = (block, gemma, (gem if gemma else qwen).through, net, ids, pos, head)
        groups.append(
            aligned(*args, weights, levels) | double(*args, frozen, 2 * levels[::4])
        )
        if j % 4 == 3:
            print("Contexts", j + 1, flush=True)
            exclusive()
    del ids, pos
    out = {}
    for name in ("x", "z", "moved", "change", "pred", "high", "delta", "boost"):
        data = np.stack(
            [r[name] for r in groups],
            axis=2 if name in ("moved", "pred", "high", "boost") else 1,
        )
        if name not in ("pred", "boost"):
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
        highError=np.stack([g["highError"] for g in groups]),
        errors=np.stack([g["errors"] for g in groups]),
        neutral=np.stack([g["neutral"] for g in groups]),
        unbound=np.stack(unbound),
    )
    out.update(
        benchmark(net, tok, block, gemma, bank, plan(), levels * 2, head, frozen)
    )
    return out
