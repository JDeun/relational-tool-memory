"""Verify a proposed minimum byte budget against the actual bounded cache."""

from numbers import Integral

import numpy as np
from rtm_repair_memodaybytes_cache import Cache


def check_boundary(batches, lines, tensor_bytes, threshold):
    """Compare first-use misses at the threshold with a cache one byte smaller.

    A lower-budget count of -1 means an accessed row could not be stored at all.
    Repeated texts in distinct slots are separate entries.
    """
    if (
        any(
            isinstance(n, bool) or not isinstance(n, Integral)
            for n in (tensor_bytes, threshold)
        )
        or tensor_bytes < 0
        or threshold <= 0
    ):
        raise ValueError("Expected an integer payload size and positive byte budget")
    width, limit = int(tensor_bytes), int(threshold)
    lines = np.asarray(lines, dtype=object)
    if lines.ndim != 1 or not all(isinstance(s, str) for s in lines):
        raise ValueError("Expected a vector of notice strings")
    requests = []
    seen = set()
    for batch in batches:
        slots = np.asarray(batch)
        if (
            slots.ndim != 1
            or slots.dtype != np.int64
            or ((slots < 0) | (slots >= min(len(lines), 256))).any()
            or np.unique(slots).size != slots.size
        ):
            raise ValueError("Expected distinct int64 notice slots within each batch")
        seen.update(slots.tolist())
        requests.append((slots, lines[slots].tolist()))
    if not seen:
        raise ValueError("An empty trace has no first-use boundary")

    def payload(texts):
        return {"bytes": np.zeros((len(texts), width), dtype=np.uint8)}

    def replay(capacity):
        cache = Cache(capacity)
        for slots, texts in requests:
            cache.read(slots, texts, payload)
        return cache.misses

    misses = replay(limit)
    if misses != len(seen):
        raise AssertionError("Proposed budget still requires recomputation")
    try:
        below = replay(limit - 1)
    except ValueError:
        if all(8 + len(lines[i].encode("utf-8")) + width < limit for i in seen):
            raise
        below = -1
    if below != -1 and below <= len(seen):
        raise AssertionError("One byte less still avoids recomputation")
    return np.array([misses, below], dtype=np.int64)
