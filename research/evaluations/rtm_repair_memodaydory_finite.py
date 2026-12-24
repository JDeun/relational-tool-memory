"""Compare both internal intervention sites against central finite differences."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_core as c
import torch
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_train import gradients
from rtm_repair_memodaydory_verify import verify


def differences(net, tokens, loc, k):
    p = c.positions(loc)
    x = net.encode(tokens)
    pre, late = gradients(net, tokens, loc, k)[2:4]
    errors = []
    for j, g in enumerate([pre, late]):
        gradient = torch.from_numpy(g)
        v = torch.nn.functional.normalize(gradient)

        def pred(e, which=j, direction=v):
            def add(t):
                return c.shifted(t, p, e * direction)

            z = net.finish(x, k, x if which else add(x), add if which else None)
            return c.margin(net, z, p)

        actual = gradient.norm(dim=1)
        estimate = (pred(1e-5) - pred(-1e-5)) / 2e-5
        torch.testing.assert_close(actual, estimate, rtol=2e-5, atol=2e-6)
        errors.append((actual - estimate).abs().max().item())
    return errors


def check(folder):
    results = verify(folder)
    meta = json.loads((folder / "reference.json").read_text())
    with np.load(folder / "reference.npz") as oracle:
        weights = {
            k[7:]: torch.tensor(v, dtype=torch.float64)
            for k, v in oracle.items()
            if k.startswith("weight/")
        }
    tokens = torch.randint(64, (16, 11), generator=torch.Generator().manual_seed(991))
    loc = torch.tensor([[10, 3, 6], [9, 6, 3]] * 8)
    with patch.object(c, "YN", (2, 5)):
        for fn in (parallel, recurrent):
            net = Dory(meta["config"], weights, fn)
            for k in (1, 2):
                results[f"{fn.__name__}_{k}_pre_late"] = differences(
                    net, tokens, loc, k
                )
    return results


if __name__ == "__main__":
    import sys

    print(json.dumps(check(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
