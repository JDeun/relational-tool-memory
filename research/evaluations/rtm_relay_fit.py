"""Identical mini-batches, optimizer budget and label access."""

import numpy as np
import torch
from rtm_relay_models import Direct, Recurrent, encode, pair_prediction
from rtm_relay_protocol import STEPS, seed


def fit(rep, e, labels, steps=STEPS):
    x = encode(e)
    y = torch.as_tensor(labels, dtype=torch.long)
    assert y.shape == (len(e), 2)
    order = np.random.default_rng(seed(rep, 2)).integers(len(e), size=(steps, 64))
    nets = {}
    saved = {}
    for name in ("direct", "flat", "recurrent"):
        torch.manual_seed(seed(rep, 3))
        model = Direct() if name == "direct" else Recurrent()
        optim = torch.optim.Adam(model.parameters(), lr=0.012, foreach=False)
        trace = []
        for step, batch in enumerate(order, 1):
            w, p, _ = model(*(a[batch] for a in x), mode=name)
            joint = pair_prediction(w, p)
            chosen = joint[torch.arange(len(batch)), y[batch, 0], y[batch, 1]]
            loss = -chosen.clamp_min(1e-12).log().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optim.step()
            if step == 1 or step % 80 == 0:
                trace.append([step, float(loss.detach())])
        nets[name] = model.eval()
        saved[name] = {
            "steps": steps,
            "loss": trace,
            "parameters": sum(t.numel() for t in model.parameters()),
            "weights": {k: v.tolist() for k, v in model.state_dict().items()},
        }
    return nets, saved
