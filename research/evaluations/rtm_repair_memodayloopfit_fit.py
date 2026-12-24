"""Train only three shared rank-four corrections on R9619. No target panel."""

import numpy as np
import rtm_repair_memodaycausewrite_data as old
import rtm_repair_memodaymatchedfit_data as frozen
import torch
from rtm_repair_memoday_loop_candidate import RefineWrite
from rtm_repair_memodaycausewrite_pack import unpack
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodayloopfit_core import adjust, initial, output
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailpair_layer import timed
from rtm_repair_memodaywriter_core import coefficients


def fit(block, gemma, arm, mid, first, head, target):
    if any(p.requires_grad for p in block.parameters()):
        raise ValueError("Base parameters are not frozen")
    torch.manual_seed(974001)
    layer = RefineWrite(first.shape[-1]).to(first.device)
    opt = torch.optim.AdamW(
        layer.parameters(), lr=0.002, weight_decay=0.01, foreach=False
    )
    losses, grad = [], []
    base = output(block, gemma, first, head, arm)
    for j in range(33):
        opt.zero_grad(set_to_none=True)
        row, preds = [], []
        for mode in ("two", "three"):
            state, extra = adjust(mid, first, layer, head, arm, mode)
            pred = output(block, gemma, state, head, arm)
            if not j and not torch.equal(base, pred):
                raise ArithmeticError("Non-identity initialization")
            preds.append(pred.detach())
            row.append(
                torch.stack(((pred - target).square().mean(), extra.square().mean()))
            )
        terms = torch.stack(row)
        loss = (terms[:, 0] + 0.01 * terms[:, 1]).mean()
        losses.append(terms.detach())
        if j == 32:
            break
        loss.backward()
        grad.append(
            torch.nn.utils.clip_grad_norm_(
                layer.parameters(), 1.0, error_if_nonfinite=True
            )
        )
        opt.step()
    return {
        **layer.state_dict(),
        "loss": torch.stack(losses),
        "grad": torch.stack(grad),
        "basePred": base,
        "fitPred": torch.stack(preds),
    }


def train(net, gemma):
    i = int(gemma)
    head = coefficients(heads(old.previous.pair.read(9486), i), "cuda")
    data = unpack(old.read(9619))
    x, z = [torch.from_numpy(data["qg"[i] + "_" + k]).cuda() for k in ("x", "z")]
    trained = old.read(9620 + i)
    y = torch.from_numpy(data["labels"]).to(x) * 2 - 1
    chosen = torch.stack([y[..., 1], y[..., 0]])
    target = 0.83 * chosen + 0.17 * chosen.flip(0)
    signed = (
        torch.tensor([-2.0, 2.0], device=x.device)[:, None, None, None]
        * torch.from_numpy(frozen.read(9703)["mask"][i]).to(x)[None, :, :, None]
    )
    rows = []
    for arm in range(3):
        exclusive()
        weights = [torch.from_numpy(trained[k][2, arm]).cuda() for k in "ABCVU"]
        mid, first = initial(x, z, head, weights, arm, signed)
        raw, ns = timed(
            fit,
            net.model.language_model.layers[16],
            gemma,
            arm,
            mid,
            first,
            head,
            target,
        )
        rows.append(
            {k: v.detach().cpu().numpy() for k, v in raw.items()}
            | {"ns": np.asarray(ns)}
        )
        del raw
        print("Trained", arm, flush=True)
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}
