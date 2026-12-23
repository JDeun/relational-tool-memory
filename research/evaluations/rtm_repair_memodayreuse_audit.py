"""R8559. Reconstruct the session lookups and score matched policy reversals."""

import numpy as np
from rtm_repair_memodaycontext_recount import _codes, _recover


def _notices():
    from rtm_repair_memodayreuse_text import bank, places

    return np.asarray(bank()), np.asarray(places())


def _schedule(public):
    order = np.random.default_rng(855301).permutation(256)
    prompts, places = _notices()
    np.testing.assert_array_equal(public["prompts"], prompts[order])
    np.testing.assert_array_equal(public["places"], places[order])
    rng = np.random.default_rng(855303)
    subset = np.array([rng.permutation(32)[:5] for _ in range(256)])
    rotations = np.empty((256, 4), dtype=np.int64)
    for i in range(0, 256, 4):
        arms = rng.permutation(4)
        offsets = rng.permutation(4)
        rotations[i : i + 4] = arms[(np.arange(4) - offsets[:, None]) % 4]
    np.testing.assert_array_equal(_codes(public["orders"], (256, 5), hi=31), subset)
    np.testing.assert_array_equal(_codes(public["schedule"], (256, 4), hi=3), rotations)
    return order, subset


def _raw(raw, key, shape, dtype=np.int64, hi=7):
    x = _codes(raw[key], shape, hi=hi)
    if x.dtype != dtype:
        raise ValueError(f"Unexpected storage type for {key}")
    return x


def _versions(extra):
    versions = _codes(extra["versions"], (3, 32, 2))
    # Independently match both replies against a unique supplier for each
    # account, including the corrupted response and the single exception.
    _recover(
        {**extra, "test": versions[0], "wrong": versions[1], "restored": versions[2]},
        "test",
    )
    return versions.astype(np.int64, copy=False)


def audit(raw, public, extra):
    """Return one model's exact paired accuracy and evidence-change diagnostics."""
    order, subset = _schedule(public)
    versions = _versions(extra)
    grid = _raw(raw, "grid", (256, 4, 3, 32))
    pred = _raw(raw, "pred", (256, 4, 15))
    off = _raw(raw, "off", (256,))
    tables = _raw(raw, "tables", (256, 8, 8), np.uint8)
    choices = _raw(raw, "choices", (256,), np.uint8, 1)
    calls = _raw(raw, "calls", (3,), hi=10400)
    np.testing.assert_array_equal(calls, (256 + 4) * 4 * 5 * 2)
    sizes = _raw(raw, "sizes", (256, 4), hi=np.iinfo(np.int64).max)
    if not (sizes > 0).all() or (sizes != sizes[0]).any():
        raise ValueError("Expected fixed nonempty feature and table payload sizes")
    np.testing.assert_array_equal(sizes[0, [1, 3]], [1, 64])

    # Row-major independent table addresses and explicit phase-wise sample
    # selection avoid relying on the production lookup or its gather order.
    address = 8 * versions[..., 0] + versions[..., 1]
    replay = np.empty_like(pred)
    for p in range(256):
        direct = versions[..., choices[p]]
        internal = tables[p].ravel()[address]
        if not np.array_equal(direct, grid[p, 1]) or not np.array_equal(
            internal, grid[p, 3]
        ):
            raise AssertionError("Grid does not match the frozen selector or table")
        replay[p] = grid[p].take(subset[p], axis=2).reshape(4, 15)
    np.testing.assert_array_equal(pred[:, 1::2], replay[:, 1::2])

    # A policy flip changes bit one of the canonical row index, keeping
    # family, language, destination and the diagnostic order fixed.
    target = versions[0].T[((order >> 1) ^ order) & 1]
    hit = np.empty((256, 5, 32), dtype=bool)
    hit[:, :4] = grid[:, :, 0] == target[:, None]
    hit[:, 4] = off[:, None] == target
    canonical = hit[np.argsort(order)].reshape(32, 2, 2, 2, 5, 32)
    joint = np.logical_and(canonical[:, :, 0], canonical[:, :, 1])
    accuracy = np.stack((hit.mean((0, 2)), joint.mean((0, 1, 2, 4))))

    def mismatch(x):
        return np.array(
            [np.count_nonzero(x[:, a] != x[:, a + 1]) for a in (0, 2)], dtype=np.int64
        )

    return {
        "accuracy": accuracy,
        "changed": np.count_nonzero(grid[:, :, 1] != grid[:, :, 0], axis=(0, 2)),
        "restoreError": np.count_nonzero(grid[:, :, 2] != grid[:, :, 0], axis=(0, 2)),
        "gridMismatch": mismatch(grid),
        "timedMismatch": mismatch(pred),
        "sampleMismatch": np.count_nonzero(pred != replay, axis=(0, 2)),
        "target": target,
    }
