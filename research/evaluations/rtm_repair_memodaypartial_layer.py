"""R9651-52. Paired full, split and graded live paths using frozen parameters."""

import numpy as np
import rtm_repair_memodaycausesplit_layer as split
import rtm_repair_memodaycausewrite_data as m
import rtm_repair_memodaymixgain_fit as mix
import rtm_repair_memodaypartial_data as study
import torch
from rtm_repair_memodayboost_layer import fixed
from rtm_repair_memodaycausesplit_layer import decide, write
from rtm_repair_memodaycausewrite_layer import aligned, merge
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixcost_layer import hints
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayselectgain_layer import detector_params
from rtm_repair_memodaytailpair_layer import setup, timed
from rtm_repair_memodaywriter_core import coefficients


def benchmark(net, tok, block, gemma, bank, head, banks, gate):
    policy = study.read(9650)
    p = {k: policy[k] for k in ("tick", "cause", "order")}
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
    bank = study.read(9648)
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
    old = m.previous.writer.read(9553 + i)
    legacy_weights = fixed(
        [[torch.from_numpy(old[k][j]).cuda() for k in "ABVU"] for j in range(3)]
    )
    prior = (legacy_weights, detector, reader, params)
    trained = m.read(9620 + i)
    banks = [
        [[torch.from_numpy(trained[k][c, j]).cuda() for k in "ABCVU"] for j in range(3)]
        for c in range(3)
    ]
    levels = torch.arange(-1.0, 2.0, device="cuda").view(3, 1, 1, 1)
    groups, lengths, masked = [], [], []
    for j in range(16):
        main = setup(tok, bank, j)
        lengths.append([int(main[1][1].sum()) + 32, main[0].numel()])
        groups.append(
            aligned(
                block,
                gemma,
                (gem if gemma else qwen).through,
                net,
                main,
                head,
                banks,
                levels,
                prior,
                hints(bank, j, "cuda"),
            )
        )

        masked.append(
            split.aligned(
                net,
                block,
                gemma,
                (gem if gemma else qwen).through,
                main,
                head,
                banks,
                hints(bank, j, "cuda"),
                prior[1:],
            )
        )
        if j % 4 == 3:
            print("Contexts", j + 1, flush=True)
            exclusive()
    del main
    out = merge(groups)
    for key, v in split.merge(masked).items():
        if key in ("x", "z", "prob"):
            np.testing.assert_array_equal(out[key], v)
        else:
            out["split_" + key] = v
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
    out.update(benchmark(net, tok, block, gemma, bank, head, banks, prior[1:]))
    return out
