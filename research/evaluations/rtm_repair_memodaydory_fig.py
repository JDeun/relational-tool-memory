"""FIG. Store four predictive probabilities in the current read's null space."""

import json
from fractions import Fraction
from itertools import product

import rtm_repair_memodaydory_spruce as s
import torch

DT = torch.float64
MODES = ("absolute", "quarter", "small", "tiny")
STEP = {"quarter": 1 / 4, "small": 1 / 64, "tiny": 1 / 1024}
SEEDS = tuple(range(1774101, 1774105))
SITES = (0, 2, 4)


def axes(op):
    # Project coordinate axes into the kernel; no future token is consulted.
    if op.shape != (8, 24):
        raise ValueError("expected an 8 by 24 read")
    mat = torch.eye(24, dtype=DT) - op.T @ torch.linalg.solve(op @ op.T, op)
    cols = []
    for _ in range(4):
        n = mat.square().sum(0)
        i = int((n >= n.max() - 1e-12).nonzero()[0, 0])
        v = mat[:, i] / n[i].sqrt()
        cols.append(v)
        mat = mat - v[:, None] * v[None, :]
    basis = torch.stack(cols, 1)
    if (op @ basis).abs().max() > 1e-10 or (
        basis.T @ basis - torch.eye(4, dtype=DT)
    ).abs().max() > 1e-10:
        raise ArithmeticError("unstable current-read kernel")
    return basis


def encode(base, basis, m, mode):
    axes_old = base @ basis
    if mode == "absolute":
        target = m - 0.5
    else:
        step = STEP[mode]
        code = m / 2 - 0.25
        target = step * ((axes_old / step - code).round() + code)
    return (target - axes_old) @ basis.T


def valid(m):
    x = m.clamp(0, 1)
    q, b, c0, c1 = x.unbind(1)
    return torch.stack((q, b, c0.minimum(1 - q), c1.minimum(q)), 1)


def decode(state, basis, mode):
    coord = state @ basis
    if mode == "absolute":
        return valid(coord + 0.5)
    raw = coord / STEP[mode]
    return valid(2 * (raw - raw.round()) + 0.5)


def pack(data, key):
    return torch.tensor(
        [[float(Fraction(t)) for t in row[key]["m"]] for row in data], dtype=DT
    )


@torch.no_grad()
def diagnostic(seed):
    stack = s.a.t.make(seed)
    m = valid(torch.tensor(list(product((0.0, 1.0), repeat=4)), dtype=DT))
    rows = []
    for site in SITES:
        base, op = s.base(stack, site)
        b = axes(op)
        for mode in MODES:
            delta = encode(base, b, m, mode)
            state = base + delta
            recovery = (decode(state, b, mode) - m).abs().max().item()
            error = (delta @ op.T).abs().max().item()
            length = delta.norm(dim=-1).max().item()
            if mode in STEP and length > STEP[mode] + 1e-10:
                raise ArithmeticError("four dimensions exceed the rounding bound")
            rows.append(
                {
                    "seed": seed,
                    "site": site,
                    "mode": mode,
                    "recovery": recovery,
                    "raw_error": error,
                    "max_norm": length,
                }
            )
    return rows


if __name__ == "__main__":
    s.a.t.setup()
    print(
        json.dumps(
            [r for seed in SEEDS for r in diagnostic(seed)],
            sort_keys=True,
            allow_nan=False,
        )
    )
