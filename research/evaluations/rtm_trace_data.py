"""R6039. Reconstruct prior diagnostics from the two different execution paths."""

from itertools import product

import numpy as np
import rtm_prefix_transfer_data as data
import rtm_trace_tools as tools

io = data.io
REG = "a108abc7e864679c4346b6d41e9e73a6bf21440f"
DEST = data.file(6039, "trace-tools")
WORLDS = ("stable", "newFlag", "flipReturn", "collapse")


def history(table, state, family):
    # The simulator sees the version pair. The logger uses only the probe
    # bits, chosen converter, and the actual receiver's rejection bit.
    if state.ndim != 3 or state.shape[1:] != (24, 8) or family.shape != state.shape[:2]:
        raise ValueError("Expected groups of eight targets")
    s = table["status"]
    np.testing.assert_array_equal(s, np.broadcast_to(s[..., :1], s.shape))
    f = family[..., None]
    sender = table["bits"][f, state, 0]
    failed = table["bits"][f, state, 1] == 0
    index = np.argmax(failed, axis=-1)[..., None]
    extra = np.take_along_axis(sender, index, -1)
    share = np.where(failed, 2 - extra, 0)
    single = 2 - sender
    y0 = s[f, state, single, 0]
    y1 = s[f, state, share, 0]
    if np.any((y1 != 0) & ~failed):
        raise ValueError("Unexpected failure on an unchanged wire")
    log0 = np.where(y0 == 0, single, 0)
    log1 = np.where(failed, np.where(y1 == 0, share, 3 - share), 0)
    np.testing.assert_array_equal(log0, log1)
    # Audit outside the logger. Zero means there was no directional failure.
    np.testing.assert_array_equal(log0, np.where((state == 1) | (state == 2), state, 0))
    return {
        "counts": np.stack([(log0 == j).sum(-1) for j in (1, 2)], -1),
        "reject": np.stack([y0.sum(-1), y1.sum(-1)], -1).astype(np.int8),
    }


def sample(table, seed, n, held):
    rng = np.random.default_rng(seed)
    combos = np.array(list(product(range(2), repeat=3)))
    keys = combos[rng.random((n, 3, 8)).argsort(-1)].reshape(n, 24, 3)
    family = rng.random((n, 24)).argsort(-1) % 2 + 2 * int(held)
    attr = rng.integers(0, 3, (n, 1))
    bit = rng.integers(0, 2, (n, 1))
    active = np.take_along_axis(keys, attr[:, :, None], 2)[..., 0] == bit
    time = np.arange(24)
    if held:
        other = (attr + rng.integers(1, 3, (n, 1))) % 3
        moved = np.take_along_axis(keys, other[:, :, None], 2)[..., 0] == bit
        strong = np.stack(
            [
                active,
                np.where(time < 12, active, moved),
                active ^ ((time >= 8) & (time < 16)),
                active,
            ]
        )
        error = np.where(strong, 0.09, 0.47)
        error[3, :, 12:] = 0.50
    else:
        flip = rng.random((n, 1)) < 0.5
        change = rng.integers(10, 16, (n, 1))
        strong = active ^ (flip & (time >= change))
        error = np.where(
            strong, rng.uniform(0.03, 0.12, (n, 1)), rng.uniform(0.32, 0.50, (n, 1))
        )[None]
    # All held conditions share nuisance draws, including the orientation.
    dominant = rng.integers(0, 2, (n, 24, 1))
    chance = rng.random((n, 24, 8))
    wrong = rng.random((n, 24, 8)) < error[..., None]
    state = np.where(
        chance < 0.17, 0, np.where(chance >= 0.87, 3, 1 + (dominant ^ wrong))
    )
    shape = error.shape
    fields = history(
        table, state.reshape(-1, 24, 8), np.broadcast_to(family, shape).reshape(-1, 24)
    )
    high = rng.choice(4, (n, 192), p=[0.17, 0.35, 0.35, 0.13])
    return {
        "keys": keys,
        "family": family,
        "state": state.astype(np.int8),
        "high": high.astype(np.int8),
        "error": error,
        **{k: v.reshape(*shape, 2) for k, v in fields.items()},
    }


def report():
    v = tools.table()
    for name, seed, n in (("train", 603901, 384), ("dev", 603902, 96)):
        group = sample(v, seed, n, False)
        v.update({name + "_" + k: t for k, t in group.items()})
    return {
        "run": 6039,
        "registration": REG,
        "families": tools.FAMILIES,
        "layout": "Wire evidence by tool, state, action, record. Groups: single training regime, stream, time, item. Counts are visible after either action. No test states.",
    }, v


if __name__ == "__main__":
    io.save(DEST, *report())
