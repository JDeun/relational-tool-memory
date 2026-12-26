"""LEMON. Write each posterior coordinate in one value column and compensate locally."""

import json
import math

import rtm_repair_memodaydory_fig as f
import torch

SEEDS = tuple(range(1776201, 1776205))
MODES = ("separate", "absolute", "small", "tiny", "fixed", "selected")
SCALE = 1 / 1024


def rounded(x):
    return x.to(torch.bfloat16).to(f.DT)


def external(m, centered=False):
    return f.valid(rounded(m - 0.5) + 0.5 if centered else rounded(m))


def choose(current, op, fixed=False):
    if current.shape != (1, 24) or op.shape != (8, 24):
        raise ValueError("one prefix and eight independent reads required")
    columns = []
    for col in range(4 if fixed else 8):
        head, value = divmod(col, 2)
        slots = [6 * head + 2 * j + value for j in range(3)]
        options = []
        for idx in slots[:1] if fixed else slots:
            pivot = max(
                (p for p in slots if p != idx), key=lambda j: abs(float(op[col, j]))
            )
            if op[col, pivot] == 0:
                continue
            ratio = float(op[col, idx] / op[col, pivot])
            bound = (abs(float(current[0, idx])) + SCALE / 2) * math.hypot(1, ratio)
            options.append((bound, idx, pivot, ratio))
        if options:
            columns.append(min(options))
    if len(columns) < 4:
        raise ArithmeticError("need four compensable value columns")
    return columns if fixed else sorted(columns)[:4]


def localized(current, op, m, fixed=False):
    columns = choose(current, op, fixed)
    dest = current.expand(len(m), -1).clone()
    for k, (_, idx, pivot, ratio) in enumerate(columns):
        dest[:, idx] = (m[:, k] - 0.5) * SCALE
        dest[:, pivot] -= (dest[:, idx] - current[0, idx]) * ratio
    return dest, [idx for _, idx, _, _ in columns]


def write(base, op, m, mode):
    """Use the same rounded baseline. Apply one final conversion before the raw read."""
    current = rounded(base)
    if mode == "separate":
        dest, layout = current.expand(len(m), -1), None
    elif mode in ("fixed", "selected"):
        dest, layout = localized(current, op, m, mode == "fixed")
    elif mode in ("absolute", "tiny", "small"):
        layout = f.axes(op)
        dest = current + f.encode(current, layout, m, mode)
    else:
        raise ValueError("invalid write")
    return rounded(dest) - base, layout


def read(state, layout, mode):
    if mode == "separate":
        raise ValueError("external vector required")
    if mode in ("fixed", "selected"):
        return f.valid(state[:, layout] / SCALE + 0.5)
    return f.decode(state, layout, mode)


@torch.no_grad()
def bounds(seed):
    stack = f.s.a.t.make(seed)
    rows = []
    for site in f.SITES:
        base, op = f.s.base(stack, site)
        old = rounded(base)
        m = torch.tensor(
            [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]],
            dtype=f.DT,
        )
        for mode in ("fixed", "selected"):
            fixed = mode == "fixed"
            dest, slots = localized(old, op, m, fixed)
            norm = (dest - old).norm(dim=1).max().item()
            limit = math.sqrt(sum(row[0] ** 2 for row in choose(old, op, fixed)))
            if norm > limit + 1e-10:
                raise ArithmeticError("disjoint-column bound violated")
            rows.append(
                {
                    "seed": seed,
                    "site": site,
                    "mode": mode,
                    "slots": slots,
                    "limit": limit,
                    "norm": norm,
                    "before": float(((dest - old) @ op.T).abs().max()),
                    "after": float(((rounded(dest) - old) @ op.T).abs().max()),
                }
            )
    return rows


if __name__ == "__main__":
    f.s.a.t.setup()
    print(
        json.dumps(
            [r for seed in SEEDS for r in bounds(seed)], sort_keys=True, allow_nan=False
        )
    )
