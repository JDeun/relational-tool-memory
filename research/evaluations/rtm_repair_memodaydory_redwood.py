"""REDWOOD. Controlled distillation into a persistent matrix, value, or direct path."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_cypress as cy
import rtm_repair_memodaydory_elm as e
import torch
import torch.nn.functional as F

SEEDS = (1745301, 1745302, 1745303)
MODELS = ("v", "matrix", "direct")


def matrix_loss(params, stack, rows, exact=False, carry=0.25):
    st = e.ash.initial(stack, len(rows[0][0]))
    caches = (st, st)
    obj = 0
    for depth, (z, q, tokens, y) in enumerate(rows):
        h, caches = cy.step(
            stack, caches, tokens, e.encode(params, z, q), direct=exact, carry=carry
        )
        out = h @ params[-2] + params[-1]
        obj = obj + F.cross_entropy(out[:, 5:], y[:, 1:])
        if depth < 2:
            mask = F.pad(z[:, 3:].bool(), (1, 0))
            obj = obj + F.cross_entropy(
                out[:, :5].masked_fill(mask, -torch.inf), y[:, 0].long()
            )
    return obj


def train(device, seed):
    stack = e.ash.t.make(seed)
    batch = e.batches(seed, e.table(device["policies"]))
    models = {}
    for key in MODELS:
        params = [w.requires_grad_() for w in e.parameters(seed)]
        opt = torch.optim.Adam(params, lr=0.02, foreach=False)
        costs = []
        for rows in batch:
            opt.zero_grad(set_to_none=True)
            obj = (
                matrix_loss(params, stack, rows)
                if key == "matrix"
                else e.loss(params, stack, rows, key)
            )
            obj.backward()
            opt.step()
            costs.append(obj.detach())
        models[key] = {
            "params": [w.detach().tolist() for w in params],
            "loss": torch.stack(costs).reshape(4, -1).mean(1).tolist(),
        }
    return {"seed": seed, "device": device["seed"], "models": models}


if __name__ == "__main__":
    e.ash.t.setup()
    source = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            [train(row, s) for row, s in zip(source, SEEDS, strict=True)],
            allow_nan=False,
            sort_keys=True,
        )
    )
