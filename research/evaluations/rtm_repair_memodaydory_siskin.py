"""SISKIN. Retrain identical recurrent models under fixed or coherent controls."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_robin as r
import torch
import torch.nn.functional as F

SEEDS = (1758201, 1758202, 1758203)
KEYS = ("trained", "fixed", "clear", "coherent")


def logits(ans, links, key):
    if key not in KEYS:
        raise ValueError("unknown control")
    if key != "coherent":
        return links
    conditional = links.reshape(-1, 3, 2, 4).log_softmax(2)
    return (conditional + ans.log_softmax(1)[:, None, None, :]).flatten(2)


def loss(stack, params, batch, key):
    z, q, obs, now, links, later = batch
    mode = "trained" if key == "coherent" else key
    state = r.start(stack, len(z), "mid")
    state, *_ = r.step(stack, params, "mid", state, z[:, :3], q, 0, True, mode)
    state, ans, dist, _ = r.step(
        stack, params, "mid", state, z[:, 3:], q, 1, True, mode
    )
    dist = logits(ans, dist, key)
    _, end, _, _ = r.step(stack, params, "mid", state, obs, q, 2, True, mode)
    return (
        F.cross_entropy(ans, now)
        + F.cross_entropy(dist.flatten(0, 1), links.flatten(0, 1))
        + F.cross_entropy(end, later)
    )


def train(item, seed):
    stack = r.a.t.make(seed)
    batches = r.batches(item["teacher"]["grids"]["product"], seed)
    models = {}
    for k in KEYS:
        params = [w.requires_grad_() for w in r.parameters(seed)]
        opt = torch.optim.Adam(params, lr=0.01, foreach=False)
        vals = []
        for b in batches:
            opt.zero_grad(set_to_none=True)
            obj = loss(stack, params, b, k)
            obj.backward()
            opt.step()
            vals.append(obj.detach())
        models[k] = {
            "params": [w.detach().tolist() for w in params],
            "loss": torch.stack(vals).reshape(4, -1).mean(1).tolist(),
        }
    return {"device": item["seed"], "seed": seed, "models": models}


if __name__ == "__main__":
    r.a.t.setup()
    data = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            [train(d, s) for d, s in zip(data, SEEDS, strict=True)],
            sort_keys=True,
            allow_nan=False,
        )
    )
