"""R9742-43. Real two-position interventions and matched step budgets."""

import numpy as np
import rtm_repair_memodaycausewrite_data as m
import rtm_repair_memodayloopfit_data as study
import rtm_repair_memodaymixgain_fit as mix
import torch
from rtm_repair_memoday_loop_candidate import RefineWrite
from rtm_repair_memodaycausesplit_layer import read, write
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodayloopfit_core import adjust, initial, output
from rtm_repair_memodaymixcost_layer import classify, hints
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayselectgain_layer import detector_params
from rtm_repair_memodaytailpair_layer import setup, timed
from rtm_repair_memodaywriter_core import apply_ffn, coefficients, predict

PATHS = (
    (0, "three"),
    (0, "two"),
    (1, "three"),
    (2, "three"),
    (1, "one"),
    (2, "one"),
    (0, "one"),
    None,
    (0, "half"),
    (0, "independent"),
    (0, "three"),
    (0, "three"),
    (1, "two"),
    (2, "two"),
    (0, "reset"),
)


def decide(block, gemma, x, z, head, modules, bank, j, s, active, mask):
    if j == 7:
        return predict(z.mean(0), head, "avgZ")
    if j >= 15:
        return read(block, gemma, j - 10, x, z, head, bank, s * mask, float(active))
    arm, mode = PATHS[j]
    if not active:
        return predict(
            (x if arm == 1 else z).mean(0), head, "avgX" if arm == 1 else "avgZ"
        )
    mid, first = initial(x, z, head, bank[arm], arm, (-s if j == 10 else s) * mask)
    state, _ = adjust(mid, first, modules[arm], head, arm, mode)
    return output(block, gemma, state, head, arm)


def collect(
    net, block, through, gemma, panel, ctx, main, head, banks, modules, gate, levels
):
    ids, pos = main
    before, zfull = through(net, ids)[-2:]
    x, z = before[pos], zfull[pos]
    prob, _ = classify(x, hints(panel, ctx, x.device), *gate)
    mask = (prob >= 0.5)[:, None]
    grid = torch.stack(
        [
            torch.stack(
                [
                    torch.stack(
                        [
                            decide(
                                block,
                                gemma,
                                x,
                                z,
                                head,
                                modules,
                                banks[b],
                                j,
                                s,
                                d != 1,
                                mask,
                            )
                            for d, s in enumerate(levels)
                        ]
                    )
                    for b in range(3)
                ]
            )
            for j in range(18)
        ]
    )
    b = ctx % 3
    errors, shifts, states, live = [], [], [], []
    # One signed source per context at both budgets, plus a true no-op.
    d = 2 * (ctx // 3 % 2)
    mid, first = initial(x, z, head, banks[b][0], 0, levels[d] * mask)
    for mode in ("three", "two", "off"):
        if mode == "off":
            shift = torch.zeros_like(x)
        else:
            state, _ = adjust(mid, first, modules[0], head, 0, mode)
            shift = state - x
        with write(block, gemma, pos, shift):
            actual = through(net, ids)[-1]
        target = actual[pos]
        diff = (actual - zfull).abs()
        neutral = diff.max() if mode == "off" else diff.new_zeros(())
        diff[pos] = 0
        errors.append(
            torch.stack(
                (
                    (target - apply_ffn(block, gemma, x + shift)).abs().max(),
                    diff.max(),
                    neutral,
                )
            )
        )
        shifts.append(shift)
        states.append(target.mean(0))
        live.append(predict(target.mean(0), head, "avgZ"))
    return {
        k: v.cpu().numpy()
        for k, v in {
            "x": x,
            "z": z,
            "prob": prob,
            "grid": grid,
            "shift": torch.stack(shifts),
            "moved": torch.stack(states),
            "live": torch.stack(live),
            "errors": torch.stack(errors),
        }.items()
    }


def benchmark(block, gemma, head, banks, modules, raw, levels):
    plan = study.read(9739)
    x, z, mask = (
        torch.as_tensor(v, device="cuda")
        for v in (raw["x"], raw["z"], raw["prob"] >= 0.5)
    )
    pre = [(block, gemma, x[:, j], z[:, j], head, modules) for j in range(16)]
    for j in study.TIMED_IDS:
        decide(*pre[0], banks[0], j, levels[0], True, mask[0, :, None])
    ns = np.empty((5, 4, 32, 10, 3), np.int64)
    scores = np.empty((5, 4, 32, 10, 16), np.float32)
    for r in range(5):
        exclusive()
        values = {}
        for phase, site in np.ndindex(4, 32):
            ctx = site % 16
            b, d = divmod(int(plan["steps"][phase, site]), 3)
            gate = mask[ctx, :, None]
            s = levels[d]
            for k in plan["order"][r, phase, site].tolist():
                idx = (r, phase, site, k)
                values[idx], ns[idx] = timed(
                    decide, *pre[ctx], banks[b], study.TIMED_IDS[k], s, d != 1, gate
                )
        for idx, value in values.items():
            scores[idx] = value.cpu().numpy()
        del value, values
        print("Trial", r + 1, flush=True)
    return {"scores": scores, "ns": ns, "order": plan["order"], "steps": plan["steps"]}


def capture(net, tok, gemma):
    import rtm_repair_memodayfocusgem_train as gem
    import rtm_repair_memodayfocuspair_train as qwen
    from rtm_repair_memodaypacked_layer import GENERAL

    i = int(gemma)
    block = net.model.language_model.layers[16]
    panel = study.read(9737)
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
        [[torch.from_numpy(trained[k][b, j]).cuda() for k in "ABCVU"] for j in range(3)]
        for b in range(3)
    ]
    params = study.read(9740 + i)
    modules = []
    for arm in range(3):
        module = RefineWrite((1024, 1536)[i])
        module.load_state_dict(
            {k: torch.from_numpy(params[k][arm]) for k in module.state_dict()}
        )
        modules.append(module.cuda().eval().requires_grad_(False))
    levels = torch.tensor([-2.0, 0.0, 2.0], device="cuda")
    rows, lengths = [], []
    for j in range(16):
        main = setup(tok, panel, j)
        lengths.append([int(main[1][1].sum()) + 32, main[0].numel()])
        rows.append(
            collect(
                net,
                block,
                through,
                gemma,
                panel,
                j,
                main,
                head,
                banks,
                modules,
                gate,
                levels,
            )
        )
        if j % 4 == 3:
            print("Contexts", j + 1, flush=True)
            exclusive()
    del main
    dims = {"prob": 0, "grid": 3, "shift": 2}
    out = {k: np.stack([v[k] for v in rows], axis=dims.get(k, 1)) for k in rows[0]}
    out["lengths"] = np.asarray(lengths)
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

    out.update(benchmark(block, gemma, head, banks, modules, out, levels))
    return out
