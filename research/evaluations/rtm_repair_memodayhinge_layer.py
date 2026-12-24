"""R9696-97. Radius and signed shift on identical state pairs."""

import numpy as np
import rtm_repair_memodaycausewrite_data as m
import rtm_repair_memodayhinge_data as study
import rtm_repair_memodayhinge_geometry as geometry
import rtm_repair_memodaymixgain_fit as mix
import torch
from rtm_repair_memodaycausesplit_layer import write
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayselectgain_layer import detector_params
from rtm_repair_memodaytailpair_layer import setup
from rtm_repair_memodaytrustscale_layer import collect, merge
from rtm_repair_memodaywriter_core import coefficients


def capture(net, tok, gemma, *, training=None, panel=None, policy=None, second=None):
    import rtm_repair_memodayfocusgem_train as gem
    import rtm_repair_memodayfocuspair_train as qwen
    from rtm_repair_memodaypacked_layer import GENERAL

    i = int(gemma)
    block = net.model.language_model.layers[16]
    panels = (study.read(9693) if panel is None else panel,)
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
    trained = m.read(9620 + i) if training is None else training
    banks = [
        [
            [torch.from_numpy(trained[k][c, j]).cuda() for k in "ABCVU"]
            for j in (range(3) if training is None else (0, 2, 3))
        ]
        for c in range(3)
    ]
    pair_banks = (
        None
        if training is None
        else [
            [
                [torch.from_numpy(trained[k][c, j]).cuda() for k in "ABCVU"]
                for j in (1, 2, 3)
            ]
            for c in range(3)
        ]
    )
    pairs = []
    levels = torch.arange(-4.0, 5.0, device="cuda") / 2
    panelrows = []
    for bank in panels:
        groups, lengths, radii = [], [], []
        for j in range(16):
            main = setup(tok, bank, j)
            lengths.append([int(main[1][1].sum()) + 32, main[0].numel()])
            groups.append(
                collect(
                    net, block, through, gemma, bank, j, main, head, banks, gate, levels
                )
            )
            if pair_banks is not None:
                pairs.append(
                    collect(
                        net,
                        block,
                        through,
                        gemma,
                        bank,
                        j,
                        main,
                        head,
                        pair_banks,
                        gate,
                        levels,
                    )
                )
            radii.append(
                geometry.sample(
                    net,
                    block,
                    through,
                    gemma,
                    main,
                    j,
                    head,
                    banks,
                    levels,
                    groups[-1],
                    study.RADII,
                )
            )
            if j % 4 == 3:
                print("Panel", len(panelrows) + 1, "contexts", j + 1, flush=True)
                exclusive()
        del main
        panelrows.append({**merge(groups), "lengths": np.asarray(lengths)})
    out = {k: np.stack([row[k] for row in panelrows]) for k in panelrows[0]}
    if pairs:
        for k, v in merge(pairs).items():
            if k in ("x", "z", "prob"):
                np.testing.assert_array_equal(v, out[k][0])
            else:
                out["pair_" + k] = v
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

    out.update(geometry.merge(radii))
    out.update(
        geometry.benchmark(
            block,
            gemma,
            head,
            banks,
            levels,
            out,
            study.read(9695) if policy is None else policy,
            pair_banks=pair_banks,
        )
    )
    if second is not None:
        alternate = geometry.benchmark(
            block,
            gemma,
            head,
            banks,
            levels,
            out,
            policy,
            pair_banks=pair_banks,
            reader=second,
        )
        out.update({"odd_" + k: v for k, v in alternate.items()})
    return out
