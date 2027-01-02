"""R8719. Independent reconstruction of evidence and per-notice slot usage."""

import numpy as np


def _field(record, key, shape, low=0, high=7):
    x = np.asarray(record[key])
    if x.shape != shape or x.dtype != np.int64 or x.min() < low or x.max() > high:
        raise ValueError(f"Malformed {key}")
    return x


def _archive(ep):
    flags = _field(ep, "flags", (2, 256, 32, 2), high=1)
    offers = _field(ep, "offers", (2, 256, 32, 2))
    received = _field(ep, "received", (2, 256, 32))
    checked = _field(ep, "checked", (256, 32), low=-1)
    mask = checked >= 0
    if not np.all((offers == received[..., None]).sum(axis=-1) == 1):
        raise ValueError("Invalid archived response or ambiguous dates")
    if not np.all((offers[0] == checked[..., None]).any(axis=-1) == mask):
        raise ValueError("Recheck did not return an A date")

    # Reproduce the pre-recheck ranking and coupling without a hidden ledger.
    standard = received == offers[..., 1]
    bits = flags ^ standard[..., None]
    conflicts = np.count_nonzero(bits[0] != bits[1], axis=-1)
    priority = conflicts + np.random.default_rng(871302).random((256, 32))
    blocks = priority.reshape(-1, 8)
    cutoff = np.partition(blocks, 6, axis=1)[:, 6, None]
    np.testing.assert_array_equal(
        mask.reshape(-1, 8), blocks >= cutoff, err_msg="archive mask"
    )
    contradiction = conflicts == 2
    coupled = contradiction.sum(axis=1, keepdims=True) - contradiction <= 1
    np.testing.assert_array_equal(
        ep["coupled"], coupled, strict=True, err_msg="coupling"
    )

    flip = mask & (received[0] != checked)
    bits[0] ^= flip[..., None]
    bits[1] ^= (flip & coupled)[..., None]
    return mask, bits


def _requests(public, mask):
    """Replay eligibility and rotations without the design or schedule helpers."""
    rng = np.random.default_rng(871901)
    selected = np.zeros(256, dtype=bool)
    for start in range(0, 256, 8):
        selected[start + rng.choice(8, 2, replace=False)] = True
    account = np.empty(256, dtype=np.int64)
    for j, row in enumerate(mask):
        pool = np.flatnonzero(row == selected[j])
        account[j] = pool[rng.integers(len(pool))]
    first = rng.integers(4, size=256)
    next_state = (first + rng.integers(1, 4, size=256)) % 4
    orders = _field(public, "orders", (4, 256), high=127)
    np.testing.assert_array_equal(orders[0], 4 * account + first)
    np.testing.assert_array_equal(orders[1:], np.tile(4 * account + next_state, (3, 1)))
    plan = np.empty((128, 4), dtype=np.int64)
    for start in range(0, 128, 4):
        order = rng.permutation(4)
        shifts = rng.permutation(4)
        plan[start : start + 4] = order[(np.arange(4) - shifts[:, None]) % 4]
    np.testing.assert_array_equal(public["plan"], plan, strict=True)
    probe = 4 * np.arange(64) + np.random.default_rng(871902).integers(4, size=64)
    np.testing.assert_array_equal(public["probe"], probe, strict=True)
    return orders, plan


def _live(ep):
    base = _field(ep, "base", (32, 2))
    probe = _field(ep, "newProbe", (32, 2))
    current = _field(ep, "current", (32, 4, 2))
    if not ((probe != base).sum(axis=1) == 1).all():
        raise ValueError("Expected a single responding carrier channel")
    changed = current != base[:, None]
    status = np.where(
        (probe[:, 0] == base[:, 0])[:, None, None], changed[..., ::-1], changed
    )
    if not (np.sort(status @ np.array([2, 1]), axis=1) == np.arange(4)).all():
        raise ValueError("Missing or duplicated current states")
    return status.reshape(128, 2)


def verify_calls(public, ep, raw):
    """Check the four passes and reconstruct signed source choices by notice."""
    mask, bits = _archive(ep)
    orders, plan = _requests(public, mask)
    np.testing.assert_array_equal(raw["plan"], plan, strict=True)
    notice = np.arange(256)
    account = orders // 4
    # A standard day flips both historical bits. Reversing both receipts on
    # the damaged pass leaves the choice of which archive to trust unchanged.
    sources = bits[:, notice, account] ^ _live(ep)[orders]
    sources[:, 2] ^= 1
    a, b = sources

    def agree(pair):
        return pair[..., 0] == pair[..., 1]

    chosen = np.where((~agree(a) & agree(b))[..., None], b, a)
    signs = 1 - 2 * chosen
    np.testing.assert_array_equal(signs[2], -signs[1])
    np.testing.assert_array_equal(signs[3], signs[1])

    need = np.repeat((~agree(chosen))[..., None], 4, axis=-1)
    need[..., 1] = True
    misses = need & (need.cumsum(axis=0) == 1)
    checks = mask[notice, account].reshape(128, 8).sum(axis=1)
    if not np.all(checks == 2):
        raise ValueError("Unexpected recheck budget")
    expected = {
        "checks": np.repeat(checks[:, None], 4, axis=1),
        "calls": np.repeat((32 + checks)[:, None], 4, axis=1),
        "active": need.reshape(128, 8, 4).sum(axis=1),
        "misses": misses.reshape(128, 8, 4).sum(axis=1),
    }
    for key, values in expected.items():
        np.testing.assert_array_equal(raw[key], values, strict=True, err_msg=key)
    return signs
