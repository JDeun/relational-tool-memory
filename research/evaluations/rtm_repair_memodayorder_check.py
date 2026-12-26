"""Audit chronological slot reuse and unpadded encoder work by visit order."""

import numpy as np
from rtm_repair_memodaybytes_check import _access

_LIMIT = 256 * 1024
_COUNTERS = ("hits", "misses", "evictions", "used", "peak")


def _order(visits):
    """Reconstruct the scheduled visits as flat indices into the phase grid."""
    grid = np.arange(128, dtype=np.int64).reshape(4, 32)
    phase_rng = np.random.default_rng(873601)
    by_phase = np.concatenate([phase_rng.permutation(row) for row in grid])
    by_block = grid[:, np.random.default_rng(873602).permutation(32)].T.ravel()
    cohort_rng = np.random.default_rng(873603)
    groups = cohort_rng.permutation(32).reshape(4, 8)
    by_group = np.concatenate(
        [cohort_rng.permutation(row[group]) for group in groups for row in grid]
    )
    index = np.stack((by_phase, by_block, by_group))
    expected = np.stack(divmod(index, 32), axis=-1)
    np.testing.assert_array_equal(visits, expected, strict=True, err_msg="visits")
    for sequence in expected:
        next_phase = np.zeros(32, dtype=int)
        for phase, block in sequence:
            if next_phase[block] != phase:
                raise AssertionError("A block's chronological phases changed")
            next_phase[block] += 1
        np.testing.assert_array_equal(next_phase, np.full(32, 4))
    return index


def _trace(batches, size, lengths):
    """Replay LRU by a last-touch clock and count both prompts for every miss."""
    absent = np.iinfo(np.int64).max
    last = np.full(256, absent, dtype=np.int64)
    hit = miss = evicted = used = peak = 0
    counters = np.empty((len(_COUNTERS), 128), dtype=np.int64)
    work = np.zeros((128, 3), dtype=np.int64)
    for t, slots in enumerate(batches):
        resident = last[slots] != absent
        # Hits precede all insertions, even when a miss came first in the batch.
        for slot in slots[resident]:
            hit += 1
            last[slot] = hit + miss
        pending = slots[~resident]
        for slot in pending:
            cost = int(size[slot])
            if cost > _LIMIT:
                raise ValueError("One notice exceeds the capacity")
            while used + cost > _LIMIT:
                oldest = last.argmin()
                used -= int(size[oldest])
                last[oldest] = absent
                evicted += 1
            miss += 1
            last[slot] = hit + miss
            used += cost
            peak = max(used, peak)
        counters[:, t] = hit, miss, evicted, used, peak
        if len(pending):
            tokens = lengths[pending].ravel()
            _, counts = np.unique(tokens, return_counts=True)
            work[t] = len(pending), tokens.sum(), ((counts + 7) // 8).sum()
    return counters, work


def verify_trace(public, ep, raw, model):
    """Check all counters and return batch misses, tokens and backbone forwards."""
    if model not in ("qwen", "gemma"):
        raise ValueError("Unknown backbone")
    lengths = np.asarray(public["lengths"])
    texts = np.asarray(public["test"])
    if (
        lengths.shape != (2, 256, 2)
        or lengths.dtype != np.int64
        or (lengths <= 0).any()
    ):
        raise ValueError("Expected the two tokenizer lengths per model and notice")
    if texts.shape != (256,) or not all(isinstance(text, str) for text in texts):
        raise ValueError("Expected 256 raw notices")
    index = _order(public["visits"])
    batches, counts = _access(public, ep)
    for key, values in counts.items():
        expected = np.broadcast_to(values[index], (4, 3, 128))
        np.testing.assert_array_equal(raw[key], expected, strict=True, err_msg=key)

    i = int(model == "gemma")
    width, aux = ((1024, 1), (1536, 256))[i]
    # Both state formats include two FP32 relation scores. Only the packed
    # rows carry three separate FP32 scales. Hidden roles use one FP64 value.
    full = 8 + 4 * (2 * width + aux)
    packed = 8 + 12 + width + (aux + 1) // 2
    keys = np.asarray([8 + len(t.encode("utf-8")) for t in texts], dtype=np.int64)
    counters = np.empty((len(_COUNTERS), 4, 3, 128), dtype=np.int64)
    work = np.empty((4, 3, 128, 3), dtype=np.int64)
    for j, seq in enumerate(index):
        stream = [batches[k] for k in seq]
        for arm, n in enumerate((full, packed, 8, 8)):
            counters[:, arm, j], work[arm, j] = _trace(stream, keys + n, lengths[i])
    for key, values in zip(_COUNTERS, counters, strict=True):
        np.testing.assert_array_equal(raw[key], values, strict=True, err_msg=key)
    return work
