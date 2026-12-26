"""Random CPU tensors only. No language evaluation or model checkpoint."""

import json
from unittest.mock import patch

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_pair import apply
from rtm_repair_memodaydory_route import POLICIES, Routed
from rtm_repair_memodaydory_routeaudit import run
from test_repair_memodaydory_compact import toy

REG = "79251dfe0145ad9b2ede789cc06fe5c06f22677a"


def sample():
    tokens = torch.tensor(
        [
            [1, 4, 5, 2, 6, 7, 8, 3, 9, 10, 11, 12, 0],
            [1, 4, 5, 2, 6, 7, 8, 3, 8, 10, 11, 12, 0],
            [1, 9, 8, 7, 1, 2, 3, 5, 4, 12, 11, 12, 16],
            [1, 9, 8, 7, 1, 2, 3, 5, 4, 11, 11, 12, 16],
        ]
    )
    marks = torch.tensor([[11, 2, 6], [11, 6, 2], [12, 3, 7], [12, 7, 3]])
    spans = torch.tensor(
        [[[1, 2], [4, 6]], [[4, 6], [1, 2]], [[1, 3], [6, 7]], [[6, 7], [1, 3]]]
    )
    return tokens, marks, spans


@torch.no_grad()
def reproduce():
    rows = []
    t, m, s = sample()
    for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-10)):
        cfg, w, _ = toy(dtype)
        # Include a nonzero output bias to expose accidental double addition.
        for layer in (1, 4, 7):
            w[f"model.layers.{layer}.mixer.o_proj.bias"] = torch.linspace(
                -0.02, 0.02, 8, dtype=dtype
            )
        net = Routed(cfg, w, chunk=2)

        def base(net=net):
            ids = net.prepare(t, m)
            return apply(net, ids, m, "base", None)

        prior = base()
        for layer in (1, 4, 7):
            for policy in POLICIES:
                inside = None
                for direct in (False, True):
                    scores, mass, delta, diag = net.route(
                        t, m, s, layer, policy, direct
                    )
                    ref = run(cfg, w, t, m, s, layer, policy, direct)
                    errors = [
                        float((a - b).abs().max())
                        for a, b in zip((scores, mass, delta), ref, strict=True)
                    ]
                    if max(errors) > tol or not all(
                        torch.isfinite(x).all() for x in ref
                    ):
                        raise ArithmeticError("Inconsistent routing implementation")
                    if policy == "unchanged":
                        torch.testing.assert_close(scores, prior, rtol=0, atol=0)
                    if direct:
                        for x, y in zip(inside, (mass, delta), strict=True):
                            torch.testing.assert_close(x, y, rtol=0, atol=0)
                    else:
                        inside = mass, delta
                    torch.testing.assert_close(base(), prior, rtol=0, atol=0)
                    rows.append(
                        {
                            "dtype": str(dtype),
                            "layer": layer,
                            "policy": policy,
                            "direct": direct,
                            "maxErrors": errors,
                            "maxRatio": float(diag[:, -1].max()),
                            "maxScoreDelta": float((scores - prior).abs().max()),
                            "rollback": True,
                        }
                    )
    return {
        "registration": REG,
        "synthetic": True,
        "fields": ["score", "mass", "increment"],
        "checks": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with patch.object(core, "YN", (1, 2)):
        print(json.dumps(reproduce(), sort_keys=True, allow_nan=False))
