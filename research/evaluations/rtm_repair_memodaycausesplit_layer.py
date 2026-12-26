"""Physically retain a common correction while masking the signed source term."""

from contextlib import contextmanager

import numpy as np
import rtm_repair_memodaycausesplit_data as m
import rtm_repair_memodaycausewrite_data as prev
import rtm_repair_memodaymixgain_fit as mix
import torch
from rtm_repair_memodaycausewrite_core import center, parts
from rtm_repair_memodaycausewrite_plan import plan as original
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixcost_layer import classify, hints
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayselectgain_layer import detector_params
from rtm_repair_memodaytailcost_layer import early
from rtm_repair_memodaytailpair_layer import setup, timed
from rtm_repair_memodaywriter_core import apply_ffn, coefficients, predict


def plan():
    schedule = original()
    rng = np.random.default_rng(963401)
    schedule["order"] = np.stack([rng.permutation(11) for _ in range(32)])
    return schedule


def delta(pair, odd, even, s, active, sd):
    return s * (center(pair)[1] + sd * odd) + active * sd * even


def read(block, gemma, route, x, z, head, weights, s, active):
    odd, even = (
        parts(x, head, weights[{3: 1, 4: 2}.get(route, 0)])
        if route in (0, 3, 4, 7)
        else (0.0, 0.0)
    )
    key = "avgX" if route in (3, 5) else "avgZ"
    if route in (0, 7):
        move = delta(x, odd, even, s, active, head["avgX_sd"])
        state = (
            apply_ffn(block, gemma, x + move).mean(0)
            if route == 0
            else z.mean(0) + move
        )
    elif route in (3, 4, 5, 6):
        pair = x if key == "avgX" else z
        state = pair.mean(0) + delta(pair, odd, even, s, active, head[key + "_sd"])
    else:
        raise ValueError("Unknown split reader")
    return predict(state, head, key)


@contextmanager
def write(block, gemma, pos, move):
    if pos is None:
        yield
        return
    norm = block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
    post = block.post_feedforward_layernorm if gemma else block.mlp
    seen = []

    def before(module, args):
        seen.append("norm")
        updated = args[0].clone()
        updated[pos] += move
        return (updated, *args[1:])

    def after(module, args, out):
        seen.append("residual")
        updated = out.clone()
        updated[pos] += move
        return updated

    with norm.register_forward_pre_hook(before), post.register_forward_hook(after):
        yield
    if seen != ["norm", "residual"]:
        raise RuntimeError("Missing or repeated write")


def aligned(net, block, gemma, through, main, head, banks, signal, gate):
    ids, pos = main
    before, zfull = through(net, ids)[-2:]
    x, z = before[pos], zfull[pos]
    prob, _ = classify(x, signal, *gate)
    mask = (prob >= 0.5)[:, None]
    common, physical, moves, moved, errors = [], [], [], [], []
    for weights in banks:
        odd, even = parts(x, head, weights[0])
        shift = head["avgX_sd"] * even
        signed = center(x)[1] + head["avgX_sd"] * odd
        rows, checks = [], []
        for step in (0, -1, 1):
            move = shift + step * mask * signed
            with write(block, gemma, pos, move):
                actual = through(net, ids)[-1]
            approx = apply_ffn(block, gemma, x + move)
            diff = (actual - zfull).abs()
            diff[pos] = 0
            target = actual[pos]
            checks.append(torch.stack(((target - approx).abs().max(), diff.max())))
            rows.append(target.mean(0))
        moves.append(shift)
        moved.append(rows[0])
        out = predict(torch.stack(rows), head, "avgZ")
        physical.append(out[1:])
        controls = [
            read(block, gemma, r, x, z, head, weights, 0.0, 1.0) for r in range(3, 8)
        ]
        common.append(torch.stack((out[0], *controls)))
        errors.append(torch.stack(checks))
    return {
        k: v.cpu().numpy()
        for k, v in {
            "prob": prob,
            "x": x,
            "z": z,
            "physical": torch.stack(physical),
            "change": torch.stack(moves),
            "moved": torch.stack(moved),
            "common": torch.stack(common),
            "errors": torch.stack(errors),
        }.items()
    }


def merge(groups):
    result = {}
    for key in groups[0]:
        rows = [g[key] for g in groups]
        if key in ("common", "physical"):
            result[key] = np.stack(rows, axis=-2)
        elif key in ("prob", "errors"):
            result[key] = np.stack(rows)
        else:
            data = np.stack(rows, axis=-3)
            result[key] = data.reshape(*data.shape[:-3], 64, 4, data.shape[-1])
    return result


def decide(net, block, gemma, main, head, weights, bank, ctx, gate, arm, s):
    x = early(net, block, gemma, *main, "avgX")
    active = s.abs()
    route = arm
    if arm == 1:
        route = 0
        s = s * 0
    elif arm in (9, 20, 21):
        route = {9: 0, 20: 3, 21: 4}[arm]
    elif arm in (0, 3, 4, 5, 6, 7, 8):
        prob, _ = classify(x, hints(bank, ctx, x.device), *gate)
        s = s * (prob >= 0.5)[:, None]
        if arm == 8:
            route = 0
            active = s.abs()
    else:
        raise ValueError("Unknown split timing arm")
    z = apply_ffn(block, gemma, x) if route in (4, 6, 7) else None
    return read(block, gemma, route, x, z, head, weights, s, active)


def benchmark(net, tok, block, gemma, bank, head, banks, gate):
    p = plan()
    signs = torch.arange(-1.0, 2.0, device="cuda")
    ns = np.empty((32, 11, 3), np.int64)
    base = np.empty((32, 11), np.int64)
    scores = np.empty((32, 11, 16), np.float32)
    lengths = []
    for site, row in enumerate(p["order"]):
        ctx = site % 16
        main = setup(tok, bank, ctx)
        lengths.append([int(main[1][1].sum()) + 32, main[0].numel()])
        args = (
            net,
            block,
            gemma,
            main,
            head,
            banks[int(p["cause"][site])],
            bank,
            ctx,
            gate,
        )
        s = signs[int(p["tick"][site])]
        if site == 0:
            for arm in m.TIMED:
                decide(*args, arm, s)
        for a in row:
            j = int(a)
            torch.cuda.synchronize()
            base[site, j] = torch.cuda.memory_allocated()
            value, ns[site, j] = timed(decide, *args, m.TIMED[j], s)
            scores[site, j] = value.cpu().numpy()
            del value
        if site % 4 == 3:
            exclusive()
            print("Sites", site + 1, flush=True)
    return {
        "scores": scores,
        "ns": ns,
        "base": base,
        "timedLengths": np.asarray(lengths),
        **p,
    }


def capture(net, tok, gemma):
    import rtm_repair_memodayfocusgem_train as gem
    import rtm_repair_memodayfocuspair_train as qwen
    from rtm_repair_memodaypacked_layer import GENERAL

    i = int(gemma)
    block = net.model.language_model.layers[16]
    bank = prev.read(9617)
    base = heads(prev.previous.pair.read(9486), i)
    head = coefficients(base, "cuda")
    reader = detector_params(
        {k: v for k, v in base.items() if k.startswith("avgX_")}, "cuda"
    )
    detector = detector_params(heads(prev.previous.read(9590), i), "cuda")
    model = mix.read(9598)
    params = detector_params(
        {k: model[k][i] for k in ("loc", "sd", "w", "bias")}, "cuda"
    )
    gate = (detector, reader, params)
    trained = prev.read(9620 + i)
    banks = [
        [[torch.from_numpy(trained[k][c, j]).cuda() for k in "ABCVU"] for j in range(3)]
        for c in range(3)
    ]
    groups, lengths = [], []
    for j in range(16):
        main = setup(tok, bank, j)
        lengths.append([int(main[1][1].sum()) + 32, main[0].numel()])
        groups.append(
            aligned(
                net,
                block,
                gemma,
                (gem if gemma else qwen).through,
                main,
                head,
                banks,
                hints(bank, j, "cuda"),
                gate,
            )
        )
        if j % 4 == 3:
            print("Contexts", j + 1, flush=True)
            exclusive()
    del main
    out = merge(groups)
    unbound = []
    for text, _, _ in GENERAL:
        tokens = torch.tensor(
            [tok(text, add_special_tokens=True).input_ids], device="cuda"
        )
        kwargs = {"input_ids": tokens, "use_cache": False, "logits_to_keep": 1}
        logits = net(**kwargs).logits[0, -1]
        with write(block, gemma, None, None):
            same = net(**kwargs).logits[0, -1]
        unbound.append(
            torch.stack([(logits - same).abs().max(), logits.argmax(), same.argmax()])
            .cpu()
            .numpy()
        )
    del tokens, kwargs, logits, same
    out.update(lengths=np.asarray(lengths), unbound=np.stack(unbound))
    out.update(benchmark(net, tok, block, gemma, bank, head, banks, gate))
    return out
