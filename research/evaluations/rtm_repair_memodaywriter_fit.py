"""Train only on the pinned R9267 fold and the R9484/R9485 frozen endpoints."""

import numpy as np
import rtm_repair_memodaytailpair_data as pair
import rtm_repair_memodaywriter_data as m
import torch
from rtm_repair_memodayfocusgpu_measure import exclusive
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodaytailpair_layer import timed
from rtm_repair_memodaywriter_core import coefficients, fit


def train(net, gemma):
    i = int(gemma)
    head = coefficients(heads(pair.read(9486), i), "cuda")
    bank = pair.read(9484 + i)
    x, z = [torch.from_numpy(bank[k]).reshape(2, 16, 16, -1).cuda() for k in ("x", "z")]
    labels = m.focus.labels(m.focus.read(9267)["train_index"]).reshape(16, 16, 2)
    s = torch.arange(-4, 5, device="cuda", dtype=x.dtype).view(-1, 1, 1, 1) / 4
    y = torch.from_numpy(2 * labels - 1).to(x)
    p = (s[..., 0] + 1) / 2
    target = p * y[..., 0] + (1 - p) * y[..., 1]
    fitted, ns, base = [], [], []
    for arm in (0, 3, 4):
        exclusive()
        base.append(torch.cuda.memory_allocated())
        out, cost = timed(
            fit, net.model.language_model.layers[16], gemma, arm, x, z, head, s, target
        )
        fitted.append({k: a.cpu().numpy() for k, a in out.items()})
        ns.append(cost)
        del out
        print("Trained", arm, flush=True)
    return {k: np.stack([d[k] for d in fitted]) for k in fitted[0]} | {
        "ns": np.array(ns),
        "base": np.array(base),
    }
