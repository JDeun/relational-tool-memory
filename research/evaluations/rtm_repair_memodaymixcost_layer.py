"""Time all seven paths from resident token IDs, including lexical routing."""

import numpy as np
import rtm_repair_memodaymixgain_fit as mix
import rtm_repair_memodayselectgain_data as panel
import torch
from rtm_repair_memodayboost_layer import fixed
from rtm_repair_memodayclausegate_data import cue
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayselectgain_layer import detector_params, margin
from rtm_repair_memodayselectgain_plan import plan
from rtm_repair_memodaytailcost_layer import early
from rtm_repair_memodaytailpair_layer import setup, timed
from rtm_repair_memodaywriter_core import apply_ffn, coefficients, predict, read


def hints(bank, ctx, device):
    edges = []
    for j in range(ctx * 4, ctx * 4 + 4):
        for pair in bank["index"][j]:
            edges.append(cue(bank["questions"][j], *bank["reports"][j, pair]))
    return torch.tensor(edges, dtype=torch.float64, device=device)


def classify(x, signal, detector, reader, params):
    u, v = predict(x.double(), reader, "avgX")
    f = torch.stack(
        (
            margin(x, None, detector),
            torch.abs(u - v),
            -u * v,
            signal,
            (signal == 0).double(),
        ),
        -1,
    )
    logit = ((f - params["loc"]) / params["sd"] * params["w"]).sum(-1) + params["bias"]
    p = torch.sigmoid(logit)
    return p, (p >= 1 / 3).long() + (p >= 2 / 3).long()


def decide(
    net,
    block,
    gemma,
    bank,
    ctx,
    arm,
    main,
    control,
    level,
    head,
    weights,
    detector,
    reader,
    params,
):
    if arm not in range(7):
        raise ValueError("Unknown benchmark route")
    x = early(net, block, gemma, *main, "avgX")
    p = strength = None
    s = level
    if arm < 3:
        p, strength = classify(x, hints(bank, ctx, x.device), detector, reader, params)
        s = level * strength.view(1, 1, 16, 1)
    elif arm == 6:
        ref = early(net, block, gemma, *control, "avgX")
        s = level * 2 * (margin(x, ref, detector) > 0).view(1, 1, 16, 1)
    route = (0, 3, 4)[arm % 3]
    x = x[:, None]
    z = apply_ffn(block, gemma, x) if route == 4 else None
    value, _, _ = read(block, gemma, route, x, z, s, head, weights[arm % 3])
    return value[0, 0], p, strength


def capture(net, tok, gemma):
    i = int(gemma)
    block = net.model.language_model.layers[16]
    bank = panel.read(9586)
    control = panel.neutral(bank)
    base = heads(panel.pair.read(9486), i)
    head = coefficients(base, "cuda")
    reader = detector_params(
        {k: v for k, v in base.items() if k.startswith("avgX_")}, "cuda"
    )
    detector = detector_params(heads(panel.read(9590), i), "cuda")
    model = mix.read(9598)
    params = detector_params(
        {k: model[k][i] for k in ("loc", "sd", "w", "bias")}, "cuda"
    )
    train = panel.writer.read(9553 + i)
    weights = fixed(
        [[torch.from_numpy(train[k][j]).cuda() for k in "ABVU"] for j in range(3)]
    )
    levels = torch.arange(-1.0, 2.0, device="cuda").view(3, 1, 1, 1)
    tick = plan()["tick"]
    rng = np.random.default_rng(960401)
    order = np.stack([rng.permutation(7) for _ in range(32)])
    scores = np.empty((32, 7, 16), np.float32)
    ns = np.empty((32, 7, 3), np.int64)
    base_alloc = np.empty((32, 7), np.int64)
    prob = np.empty((32, 3, 16))
    level = np.empty(prob.shape, np.int64)
    lengths = []
    for site, row in enumerate(order):
        ctx = site % 16
        main = setup(tok, bank, ctx)
        other = setup(tok, control, ctx)
        lengths.append([int(main[1][1].sum()) + 32, main[0].numel()])
        t = int(tick[site]) // 4
        args = (main, other, levels[t : t + 1], head, weights, detector, reader, params)
        if site == 0:
            for arm in range(7):
                decide(net, block, gemma, bank, ctx, arm, *args)
        for arm in row:
            a = int(arm)
            torch.cuda.synchronize()
            base_alloc[site, a] = torch.cuda.memory_allocated()
            (out, p, k), ns[site, a] = timed(
                decide, net, block, gemma, bank, ctx, a, *args
            )
            scores[site, a] = out.cpu().numpy()
            if a < 3:
                prob[site, a] = p.cpu().numpy()
                level[site, a] = k.cpu().numpy()
            del out, p, k
        if site % 4 == 3:
            exclusive()
            print("Sites", site + 1, flush=True)
    return {
        "scores": scores,
        "tick": tick,
        "order": order,
        "prob": prob,
        "level": level,
        "ns": ns,
        "base": base_alloc,
        "lengths": np.array(lengths),
    }
