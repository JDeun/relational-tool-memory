"""WASP. Re-anchor parallel innovations using only a normalized prefix state."""

import json
import math

import rtm_repair_memodaydory_dragonfly as a
import torch

WIDTHS = (8, 16, 32, 64, 160)
INIT = 0.10


def restart(b, state):
    k, v, d, beta = a.parameters(b)
    k[:, 0, 1, :, 1] = a.A
    # Two independent seed writes on orthogonal axes. Keep their values small.
    factor = INIT * 2 * math.sqrt(a.A**2 + a.EPS) / a.A
    v[:, 0, :2, :, 0] = state.transpose(1, 2) * factor
    return k, v, d, beta


def process(b, width):
    if width < 1:
        raise ValueError("block size")
    state = b.new_zeros((len(b), 4, 2))
    state[:, :, 0] = 0.25
    parts = []
    prefix_gap = 0.0
    work = []
    for chunk in b.split(width, 1):
        raw = a.read(a.d.parallel, restart(chunk, state))
        total = raw[:, :, :, 0].sum(-1)
        work.append(3 * (chunk.shape[1] + 1))
        valid = torch.isfinite(raw).all((-2, -1)) & (total > 0)
        decoded = raw / torch.where(valid, total, 1.0)[..., None, None]
        prefix_gap = max(prefix_gap, float((decoded[:, 0] - state).abs().max()))
        if not valid.all():
            return None, {
                "invalid": int((~valid).sum()),
                "blocks_completed": len(parts),
            }
        state = decoded[:, -1]
        parts.append(decoded[:, 1:])
    return torch.cat(parts, 1), {
        "invalid": 0,
        "restart_gap": prefix_gap,
        "extra_tokens_per_scan": len(work),
        "largest_square_per_head": max(work) ** 2,
        "sum_squares_per_head": sum(n * n for n in work),
    }


def test_block(b, ref, width):
    rows, result = process(b, width)
    if rows is None:
        return {**result, "passed": False}
    diff = (rows - ref).abs().amax((-1, -2))
    bad = diff > 1e-8
    return {
        **result,
        "passed": not bool(bad.any()),
        "maximum": float(diff.max()),
        "above": int(bad.sum()),
        "negative": int((rows[:, :, :, 0] < -1e-8).any(-1).sum()),
        "first_error": int(bad.nonzero()[:, 1].min()) + 1 if bad.any() else None,
    }


def study():
    b = a.evidence(1899101, 16, 160, 19 / 32)
    ref = a.reference(b)[:, 1:]
    return {k: test_block(b, ref, k) for k in WIDTHS}


if __name__ == "__main__":
    a.setup()
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
