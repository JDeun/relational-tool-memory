"""R9660-61. Posterior strength grid and sampled live writes for two new panels."""

import numpy as np
import rtm_repair_memodaycausewrite_data as m
import rtm_repair_memodaymixgain_fit as mix
import rtm_repair_memodaytrustscale_data as study
import torch
from rtm_repair_memodaycausesplit_layer import delta, read, write
from rtm_repair_memodaycausewrite_core import parts
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixcost_layer import classify, hints
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayselectgain_layer import detector_params
from rtm_repair_memodaytailcost_layer import early
from rtm_repair_memodaytailpair_layer import setup, timed
from rtm_repair_memodaywriter_core import apply_ffn, coefficients, predict


def response(block, gemma, x, z, head, weights, arm, level, mask):
    if arm == 6:
        return predict(z.mean(0), head, "avgZ")
    route = (0, 3, 4, 5, 6, 7)[arm]
    return read(
        block, gemma, route, x, z, head, weights, level * mask, (level != 0).float()
    )


def collect(net, block, through, gemma, bank, ctx, main, head, banks, gate, levels):
    ids, pos = main
    before, zfull = through(net, ids)[-2:]
    x, z = before[pos], zfull[pos]
    prob, _ = classify(x, hints(bank, ctx, x.device), *gate)
    mask = (prob >= 0.5)[:, None]
    grids, moves, moved, errors = [], [], [], []
    for b, weights in enumerate(banks):
        grids.append(
            torch.stack(
                [
                    torch.stack(
                        [
                            response(block, gemma, x, z, head, weights, arm, s, mask)
                            for s in levels
                        ]
                    )
                    for arm in range(7)
                ]
            )
        )
        # Cover all nine strengths across contexts for all three banks.
        s = levels[(ctx + 3 * b) % 9]
        odd, even = parts(x, head, weights[0])
        move = delta(x, odd, even, s * mask, (s != 0).float(), head["avgX_sd"])
        with write(block, gemma, pos, move):
            actual = through(net, ids)[-1]
        target = actual[pos]
        moved.append(target.mean(0))
        moves.append(move)
        diff = (actual - zfull).abs()
        neutral = diff.max() if (ctx + 3 * b) % 9 == 4 else diff.new_zeros(())
        diff[pos] = 0
        errors.append(
            torch.stack(
                (
                    (target - apply_ffn(block, gemma, x + move)).abs().max(),
                    diff.max(),
                    neutral,
                )
            )
        )
    state = torch.stack(moved)
    out = {
        "x": x,
        "z": z,
        "prob": prob,
        "grid": torch.stack(grids, dim=1),
        "moved": state,
        "delta": torch.stack(moves),
        "errors": torch.stack(errors),
        "live": predict(state, head, "avgZ"),
    }
    return {k: v.cpu().numpy() for k, v in out.items()}


def merge(groups):
    dims = {"prob": 0, "grid": 3}
    return {
        k: np.stack([row[k] for row in groups], axis=dims.get(k, 1)) for k in groups[0]
    }


def decide(net, block, gemma, main, head, weights, bank, ctx, gate, arm, s):
    x = early(net, block, gemma, *main, "avgX")
    z = apply_ffn(block, gemma, x) if arm in (2, 4, 5, 6) else None
    mask = None
    if arm != 6:
        p, _ = classify(x, hints(bank, ctx, x.device), *gate)
        mask = (p >= 0.5)[:, None]
    return response(block, gemma, x, z, head, weights, arm, s, mask)


def benchmark(net, tok, block, gemma, bank, head, banks, gate):
    policy = study.read(9659)
    p = {k: policy[k] for k in ("tick", "cause", "order")}
    signs = torch.arange(-4.0, 5.0, device="cuda") / 2
    ns = np.empty((32, 7, 3), np.int64)
    base = np.empty((32, 7), np.int64)
    scores = np.empty((32, 7, 16), np.float32)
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
            for arm in study.TIMED:
                decide(*args, arm, s)
        for a in row:
            j = int(a)
            torch.cuda.synchronize()
            base[site, j] = torch.cuda.memory_allocated()
            value, ns[site, j] = timed(decide, *args, study.TIMED[j], s)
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
    panels = (study.prev.read(9648), study.read(9658))
    base = heads(m.previous.pair.read(9486), i)
    head = coefficients(base, "cuda")
    reader = detector_params(
        {k: v for k, v in base.items() if k.startswith("avgX_")}, "cuda"
    )
    detector = detector_params(heads(m.previous.read(9590), i), "cuda")
    model = mix.read(9598)
    params = detector_params(
        {k: model[k][i] for k in ("loc", "sd", "w", "bias")}, "cuda"
    )
    gate = (detector, reader, params)
    through = (gem if gemma else qwen).through
    trained = m.read(9620 + i)
    banks = [
        [[torch.from_numpy(trained[k][c, j]).cuda() for k in "ABCVU"] for j in range(3)]
        for c in range(3)
    ]
    levels = torch.arange(-4.0, 5.0, device="cuda") / 2
    panelrows = []
    for bank in panels:
        groups, lengths = [], []
        for j in range(16):
            main = setup(tok, bank, j)
            lengths.append([int(main[1][1].sum()) + 32, main[0].numel()])
            groups.append(
                collect(
                    net, block, through, gemma, bank, j, main, head, banks, gate, levels
                )
            )
            if j % 4 == 3:
                print("Panel", len(panelrows) + 1, "contexts", j + 1, flush=True)
                exclusive()
        del main
        panelrows.append({**merge(groups), "lengths": np.asarray(lengths)})
    out = {k: np.stack([row[k] for row in panelrows]) for k in panelrows[0]}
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
    out["unbound"] = np.stack(unbound)
    out.update(benchmark(net, tok, block, gemma, panels[0], head, banks, gate))
    return out
