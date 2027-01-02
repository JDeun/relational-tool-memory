"""SORREL. Protect the current read and minimize one-step linear distortion."""

import json
from itertools import product

import rtm_repair_memodaydory_vanilla as v
import torch

c = v.c
DT = v.DT


def bases(current, alternatives):
    free = v.directions(current, 16)
    _, s, right = torch.linalg.svd(alternatives @ free)
    basis = free @ right[-5:].T
    return {
        "current": free[:, :5],
        "six": v.directions(torch.cat((current, alternatives[:8]))),
        "both": basis,
    }, float(s[-5:].square().sum())


def measure(stack, site, base, axes, x, targets, reference):
    update = v.patch(base, axes, x)
    runs = [c.trace(stack, site, tokens, update) for tokens in [(5, 6, 7), (5, 7)]]
    recovery = max(float((saved @ axes - x).abs().max()) for saved, *_ in runs)
    out = {"recovery": recovery, "unit": float((targets @ axes).square().sum())}
    for i, name in [(1, "raw"), (2, "hidden")]:
        a, b = [run[i] - clean[i] for run, clean in zip(runs, reference, strict=True)]
        out[name] = {
            "current_max": max(float(y[:, 0].abs().max()) for y in (a, b)),
            "pair_mse": float(torch.stack((a[:, 1], b[:, 1])).square().mean()),
            "third_mse": float(a[:, 2].square().mean()),
        }
    out["protected"] = (
        max(recovery, out["raw"]["current_max"], out["hidden"]["current_max"]) <= v.TOL
    )
    return out


@torch.no_grad()
def audit(seed):
    stack = c.a.t.make(seed)
    rows = []
    payload = torch.tensor(list(product((-1, 1), repeat=5)), dtype=DT)
    blank = torch.zeros(32, 24, dtype=DT)
    for site in c.SITES:
        # Only the immediate alternatives enter the objective.
        fork = c.operator(stack, site)["fork"]
        axes, lower = bases(fork[:8], fork[8:])
        reference = [c.trace(stack, site, t, blank) for t in [(5, 6, 7), (5, 7)]]
        base = reference[0][0]
        stats = {
            k: measure(stack, site, base, b, payload, fork[8:], reference)
            for k, b in axes.items()
        }
        if abs(stats["both"]["unit"] - lower) > 1e-9 or any(
            r["unit"] < lower - 1e-9 for r in stats.values()
        ):
            raise ArithmeticError("unit energy below spectral bound")
        rows.append({"site": site, "seed": seed, "lower": lower, "stats": stats})
    return rows


if __name__ == "__main__":
    c.a.t.setup()
    print(
        json.dumps(
            [r for seed in range(1767101, 1767105) for r in audit(seed)],
            sort_keys=True,
            allow_nan=False,
        )
    )
