"""Fit all three causal banks and matched internal and direct paths on GB10."""

import numpy as np
import rtm_repair_memodaycausewrite_data as m
import rtm_repair_memodaymatchedfit_data as study
import torch
from rtm_repair_memodaycausewrite_pack import unpack
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymatchedfit_core import fit
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailpair_layer import timed
from rtm_repair_memodaywriter_core import coefficients


def train(net, gemma):
    i = int(gemma)
    head = coefficients(heads(m.previous.pair.read(9486), i), "cuda")
    bank = unpack(m.read(9619))
    x, z = [torch.from_numpy(bank["qg"[i] + "_" + k]).cuda() for k in ("x", "z")]
    y = torch.from_numpy(bank["labels"]).to(x) * 2 - 1
    selected = torch.stack((y[..., 1], y[..., 0]))
    s = torch.tensor([-1.0, 1.0], device=x.device).reshape(2, 1, 1, 1)
    s = 2 * s * torch.from_numpy(study.read(9703)["mask"][i]).to(x)[None, :, :, None]
    fitted = []
    for cause, q in enumerate(m.CONF):
        target = q * selected + (1 - q) * selected.flip(0)
        for arm in range(4):
            exclusive()
            base = torch.cuda.memory_allocated()
            raw, cost = timed(
                fit,
                net.model.language_model.layers[16],
                gemma,
                arm,
                x,
                z,
                head,
                s,
                target,
            )
            fitted.append(
                {k: v.cpu().numpy() for k, v in raw.items()}
                | {"ns": np.asarray(cost), "base": np.asarray(base)}
            )
            del raw
            print("Bank and learner", cause, arm, flush=True)
    return {
        k: np.stack([row[k] for row in fitted]).reshape((3, 4) + v.shape)
        for k, v in fitted[0].items()
    }
