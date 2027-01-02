"""Independent byte accounting for the R8726 bounded-reader comparison."""

import numpy as np
from rtm_repair_memodaydefer_check import _archive, _live, _requests

_WIDTHS = {"qwen": (1024, 1024, 1), "gemma": (1536, 1536, 256)}
_LIMITS = (262144, 4194304)
_COUNTERS = ("hits", "misses", "evictions", "used", "peak")


def _access(public, ep):
    """Identify requests needing a reader without reproducing an answer."""
    available, archive = _archive(ep)
    orders, _ = _requests(public, available)
    accounts = orders // 4
    notice = np.arange(256)
    # Complementing both historical bits preserves their parity. A recheck or
    # physical reversal cannot change whether an archive resolves the choice.
    # The reader is necessary only if neither archive resolves it.
    now = _live(ep)[orders]
    current_parity = now[..., 0] != now[..., 1]
    historical_parity = archive[..., 0] != archive[..., 1]
    need = (historical_parity[:, notice, accounts] != current_parity).all(axis=0)
    checks = available[notice, accounts].reshape(128, 8).sum(axis=1)
    if not (checks == 2).all():
        raise ValueError("Unexpected number of rechecks")
    # The last two passes update both receipts and any recheck in each batch.
    commits = np.where(np.arange(128) >= 64, 16 + checks, 0)
    slots = np.broadcast_to(notice, orders.shape).reshape(128, 8)
    batches = [row[take] for row, take in zip(slots, need.reshape(128, 8), strict=True)]
    return batches, {
        "checks": checks,
        "calls": 32 + checks,
        "commits": commits,
        "active": need.reshape(128, 8).sum(axis=1),
    }


def _replay(batches, size, limit):
    """Timestamp the hits before inserting misses, evicting the oldest timestamp."""
    touched = {}
    tick = hits = misses = evictions = used = peak = 0
    counters = np.empty((len(_COUNTERS), len(batches)), dtype=np.int64)
    for i, slots in enumerate(batches):
        pending = []
        for slot in slots:
            if slot in touched:
                hits += 1
                tick += 1
                touched[slot] = tick
            else:
                pending.append(slot)
        for slot in pending:
            if size[slot] > limit:
                raise ValueError("One notice exceeds the cache budget")
            while used + size[slot] > limit:
                oldest = min(touched, key=touched.__getitem__)
                del touched[oldest]
                used -= size[oldest]
                evictions += 1
            misses += 1
            tick += 1
            touched[slot] = tick
            used += size[slot]
            peak = max(peak, used)
        counters[:, i] = hits, misses, evictions, used, peak
    return counters


def verify_trace(public, ep, raw, model):
    """Verify and return five cumulative cache traces and four batch counters."""
    if model not in _WIDTHS:
        raise ValueError("Unknown backbone")
    texts = np.asarray(public["test"])
    if texts.shape != (256,) or not all(isinstance(t, str) for t in texts):
        raise ValueError("Expected 256 raw notices")
    base = np.array([8 + len(t.encode("utf-8")) for t in texts], dtype=np.int64)
    widths = _WIDTHS[model]
    full = 4 * sum(widths) + 8
    packed = sum((w + 1) // 2 for w in widths) + 12 + 8
    batches, counts = _access(public, ep)
    expected = {k: np.broadcast_to(v, (5, 2, 128)) for k, v in counts.items()}
    cache = np.empty((len(_COUNTERS), 5, 2, 128), dtype=np.int64)
    for arm, payload in enumerate((full, packed, 8, 8, 8)):
        for j, limit in enumerate(_LIMITS):
            cache[:, arm, j] = _replay(batches, base + payload, limit)
    expected.update(zip(_COUNTERS, cache, strict=True))
    for key, values in expected.items():
        np.testing.assert_array_equal(raw[key], values, strict=True, err_msg=key)
    return expected
