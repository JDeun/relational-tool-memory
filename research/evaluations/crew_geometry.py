"""Post-hoc sensitivity of the frozen symbol bridge. No trial data or trained adapter."""

import gc
import json

import torch
from crew_memory import CHANNELS, bridge, normalize


def sensitivity(tag):
    op, digest = bridge(tag)
    n = len(op.x)
    t = torch.arange(n)
    base = op.out.norm(dim=1)
    ref = op.out / base[:, None]
    centered = ref - ref.mean(0, keepdim=True)
    state = []
    late = []
    x = torch.arange(CHANNELS)
    for offset in range(CHANNELS):
        direction = torch.ones_like(x)
        # All orthogonal Walsh sign directions, with both polarities.
        for bit in range(6):
            if offset & (1 << bit):
                direction = direction * (1 - 2 * ((x >> bit) & 1))
        for amplitude in (1.0, -1.0):
            code = (direction.float() * amplitude).expand(n, -1)
            changed = normalize(op(t, code, "inside"))
            delta = (changed - op.raw).norm(dim=1) / op.raw.norm(dim=1)
            diff = (changed - normalize(op(t, code, "late"))).norm(dim=1) / op.raw.norm(
                dim=1
            )
            state.append(delta)
            late.append(diff)
    state = torch.stack(state)
    late = torch.stack(late)
    return {
        "weights": digest,
        "median_norm": base.median().item(),
        "directional_spread": centered.square().sum(1).mean().sqrt().item(),
        "relative_change_max": state.max().item(),
        "relative_change_median": state.median().item(),
        "nonlinear_gap_median": late.median().item(),
        "max_channel_fraction_median": ref.square().max(1).values.median().item(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = {}
    for tag in ("qwen", "gemma"):
        result[tag] = sensitivity(tag)
        gc.collect()
    print(json.dumps(result, sort_keys=True, allow_nan=False))
