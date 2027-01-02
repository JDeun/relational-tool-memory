"""CPU references for changing source trust, independent of the timed layer."""

import numpy as np
import rtm_repair_memodaymixfit_data as mix
import rtm_repair_memodayscalelog_data as history

eq = np.testing.assert_array_equal


def expectations():
    """Rejoin the physical codes, then rescan each edited suffix from scratch."""
    bank = history.read(9329)
    rng = np.random.default_rng(932302)
    codes = rng.choice(10**6, (16, 2), replace=False)
    first = 1 - 2 * rng.integers(2, size=16)
    direction = np.stack((first, -first))
    route = np.tile(codes, (2, 1))
    eq(bank["route"], route)
    keys, actions = bank["keys"], bank["actions"]
    eq(np.sort(keys, axis=-1), np.broadcast_to(np.sort(route), keys.shape))
    eq(np.sort(actions, axis=-1), np.broadcast_to([0, 1], actions.shape))
    # The action attached to logical code one indicates a positive direction.
    positive = actions[keys == route[None, :, 1, None]].reshape(-1, 32)
    signed = 2 * positive.astype(np.int64) - 1
    p = np.empty((3, 9, 32), dtype=np.float32)
    eq(bank["sizes"], [16, 256, 4096])
    for i, n in enumerate(bank["sizes"]):
        current = signed[-n:].copy()
        for step in range(9):
            if step:
                rows = bank["rows"][i, step - 1]
                sites = bank["addresses"][i, step - 1]
                current[rows, sites] *= -1
            if step % 2 == 0:
                eq(current, signed[-n:])
            recent = current[-8:].sum(axis=0)
            older = current[:-8].sum(axis=0)
            p[i, step] = 0.5 + 0.25 * (recent / 10 + older / (n - 6))

    labels = mix.pair.focus.labels(mix.read(9386)["index"]).reshape(16, 16, 2)
    truth = np.where(direction[..., None] > 0, labels[..., 0], labels[..., 1])
    return p, truth.astype(bool)


def reference(model, p):
    """Interpolate affine scores for avgX, avgZ, insideOnZ and write removal."""
    rows = mix.read(9392)["scores"][model, [1, 2, 4, 12], :, 4]
    left, right = (np.tile(a, (1, 2, 1)) for a in rows.transpose(1, 0, 2, 3))
    eq(left[3], right[3])
    weight = p.astype(np.float64)[:, :, None, :, None]
    return right + weight * (left - right)


def qwen(p):
    """Interpolate Qwen's quadratic score at zero, half and full left weight."""
    inside = mix.read(9392)["scores"][0, 0]
    eq(inside[0, 0], inside[1, 0])
    zero, half, one = (
        np.tile(a, (2, 1)) for a in (inside[1, 4], inside[0, 0], inside[0, 4])
    )
    w = p.astype(np.float64)[..., None]
    return (1 - w) * (1 - 2 * w) * zero + 4 * w * (1 - w) * half + w * (2 * w - 1) * one
