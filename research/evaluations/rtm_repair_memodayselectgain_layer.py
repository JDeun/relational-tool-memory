"""Time the full question contrast, a reusable reference and the paired controls."""

import numpy as np
import rtm_repair_memodayselectgain_data as m
import torch
from rtm_repair_memodayboost_layer import double, fixed
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayselectgain_plan import plan
from rtm_repair_memodaytailcost_layer import early
from rtm_repair_memodaytailpair_layer import setup, timed
from rtm_repair_memodaywriter_core import apply_ffn, coefficients, predict, read
from rtm_repair_memodaywriter_layer import write


def detector_params(params, device):
    lang = np.arange(16) // 4 % 2
    return {
        k: torch.as_tensor(v[lang], dtype=torch.float64, device=device)
        for k, v in params.items()
    }


def margin(x, reference, params):
    a, b = x.double()
    d = a - b
    key = "plain"
    if reference is not None:
        left, right = reference.double()
        d = d - (left - right)
        key = "contrast"
    return predict(d.abs(), params, key)


def decide(net, block, gemma, main, control, cached, arm, s, head, weights, detector):
    """Inputs are already resident. Only arms 8/9 may consume the cached states."""
    x = early(net, block, gemma, *main, "avgX")
    if arm in (1, 2, 11):
        route = 4 if arm == 11 else 0
        strength = s * 2 if arm == 2 else s
    elif arm in (0, 3, 4, 5, 6, 7, 8, 9, 10):
        route = {8: 0, 9: 4, 10: 0}.get(arm, arm)
        if arm == 10:
            ref = None
        elif arm in (8, 9):
            if cached is None:
                raise ValueError("Missing cached control")
            ref = cached
        else:
            ref = early(net, block, gemma, *control, "avgX")
        permit = margin(x, ref, detector) > 0
        strength = s * 2 * permit.view(1, 1, 16, 1)
    else:
        raise ValueError("Unknown timed route")
    x = x[:, None]
    z = apply_ffn(block, gemma, x) if route in (4, 6, 7) else None
    out, _, _ = read(
        block, gemma, route, x, z, strength, head, weights[{3: 1, 4: 2}.get(route, 0)]
    )
    return out[0, 0]


def measure(net, tok, block, gemma, bank, reference, levels, head, weights, detector):
    schedule = plan()
    ns = np.empty((32, 12, 3), np.int64)
    scores = np.empty((32, 12, 16), np.float32)
    base = np.empty((32, 12), np.int64)
    lengths = []
    for j, row in enumerate(schedule["order"]):
        main = setup(tok, bank, j % 16)
        control = setup(tok, reference, j % 16)
        lengths.append([int(main[1][1].sum()) + 32, main[0].numel()])
        cached = early(net, block, gemma, *control, "avgX")
        if j == 0:
            for arm in range(12):
                decide(
                    net,
                    block,
                    gemma,
                    main,
                    control,
                    cached,
                    arm,
                    levels[:1],
                    head,
                    weights,
                    detector,
                )
        k = int(schedule["tick"][j]) // 4
        s = levels[k : k + 1]
        for a in row:
            arm = int(a)
            torch.cuda.synchronize()
            base[j, arm] = torch.cuda.memory_allocated()
            value, ns[j, arm] = timed(
                decide,
                net,
                block,
                gemma,
                main,
                control,
                cached,
                arm,
                s,
                head,
                weights,
                detector,
            )
            scores[j, arm] = value.cpu().numpy()
            del value
        if j % 4 == 3:
            print("Sites", j + 1, flush=True)
            exclusive()
    return dict(
        schedule,
        ns=ns,
        base=base,
        scores=scores,
        timedLengths=np.array(lengths),
        cacheBytes=np.asarray(cached.numel() * cached.element_size()),
    )


def interventions(
    block, gemma, through, net, main, control, head, weights, levels, detector
):
    ids, pos = main
    full, z = through(net, ids)[-2:]
    x = full[pos]
    ref = early(net, block, gemma, *control, "avgX")
    decision = margin(x, ref, detector)
    permitted = (decision > 0).reshape(1, 1, 16, 1)
    args = (block, gemma, through, net, ids, pos, head, weights)
    ordinary = double(*args, levels)
    boosted = double(*args, levels * 2)
    # Verify the per-item mixture against a live write into the whole sequence.
    physical = []
    for k in (0, 2):
        s = levels[k : k + 1] * 2 * permitted
        with write(block, gemma, pos, s, head, weights[0]):
            actual = through(net, ids)[-1]
        diff = (actual - z).abs()
        diff[pos] = 0
        physical.append(
            torch.stack(
                [predict(actual[pos].mean(0), head, "avgZ"), diff.max().expand(16)]
            )
            .cpu()
            .numpy()
        )
    return {
        "x": x.cpu().numpy(),
        "z": z[pos].cpu().numpy(),
        "neutral": ref.cpu().numpy(),
        "margin": decision.cpu().numpy(),
        "physical": np.stack(physical),
        "pred": ordinary["boost"],
        "moved": ordinary["high"],
        "change": ordinary["delta"],
        "errors": ordinary["highError"],
        **boosted,
    }


def capture(net, tok, gemma):
    import rtm_repair_memodayfocusgem_train as gem
    import rtm_repair_memodayfocuspair_train as qwen
    from rtm_repair_memodaypacked_layer import GENERAL

    i = int(gemma)
    block = net.model.language_model.layers[16]
    bank = m.read(9586)
    reference = m.neutral(bank)
    head = coefficients(heads(m.pair.read(9486), i), "cuda")
    detector = detector_params(heads(m.read(9590), i), "cuda")
    trained = m.writer.read(9553 + i)
    weights = fixed(
        [[torch.from_numpy(trained[k][j]).cuda() for k in "ABVU"] for j in range(3)]
    )
    levels = torch.arange(-1.0, 2.0, device="cuda").view(3, 1, 1, 1)
    groups, lengths, controls = [], [], []
    for j in range(16):
        main = setup(tok, bank, j)
        other = setup(tok, reference, j)
        lengths.append([int(main[1][1].sum()) + 32, main[0].numel()])
        controls.append([int(other[1][1].sum()) + 32, other[0].numel()])
        groups.append(
            interventions(
                block,
                gemma,
                (gem if gemma else qwen).through,
                net,
                main,
                other,
                head,
                weights,
                levels,
                detector,
            )
        )
        if j % 4 == 3:
            print("Contexts", j + 1, flush=True)
            exclusive()
    del main, other
    out = {}
    for key in (
        "x",
        "z",
        "neutral",
        "moved",
        "high",
        "delta",
        "change",
        "pred",
        "boost",
    ):
        axis = 2 if key in ("moved", "high", "pred", "boost") else 1
        merged = np.stack([g[key] for g in groups], axis=axis)
        if key not in ("pred", "boost"):
            merged = merged.reshape(*merged.shape[:-3], 64, 4, merged.shape[-1])
        out[key] = merged
    for key in ("margin", "physical", "errors", "highError"):
        out[key] = np.stack([g[key] for g in groups])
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
    del tokens, kwargs, base, same
    out.update(
        unbound=np.stack(unbound),
        lengths=np.array(lengths),
        nullLengths=np.array(controls),
    )
    out.update(
        measure(
            net, tok, block, gemma, bank, reference, levels, head, weights, detector
        )
    )
    return out
