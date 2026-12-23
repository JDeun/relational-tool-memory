"""R9111. Reconstruct two-wave site selection and propagation from the transcripts."""

import numpy as np


def _layout(index):
    """Rebuild group order and both change mechanisms from the registered seed."""
    rng = np.random.default_rng(9109000 + index)
    codes = rng.choice(65536, 8, replace=False)
    fingerprints = codes[rng.permutation(64) // 8]
    sites = {}
    for i, code in enumerate(fingerprints):
        sites.setdefault(code, []).append(i)
    groups = np.asarray(list(sites.values()))
    draws = rng.random(64)
    independent = draws < np.array([0.25, 0.125, 0.375])[:, None]
    shared = np.empty_like(independent)
    for group in groups:
        shared[:, group] = independent[:, group[:1]]
    return fingerprints, groups, np.stack((shared, independent), axis=1)


def _replay(groups, past, change, record, k):
    """The entire second wave must be chosen before reading any of its replies."""
    sites, values = record.T
    first = groups[:k, 0]
    if not np.array_equal(sites[:k], first):
        raise ValueError("First wave did not cover the prescribed group heads")
    switched = np.flatnonzero(values[:k] != past[first])
    if switched.size:
        confirm = groups[switched[0], 1]
        second = np.concatenate(([confirm], groups[k:7, 0]))
    else:
        second = groups[k:, 0]
    if not np.array_equal(sites[k:], second):
        raise ValueError("Second wave diverged from the first-wave evidence")
    # All eight addresses have been checked before indexing any hidden changes.
    answers = values != past[sites]
    if not np.array_equal(answers, change[sites]):
        raise ValueError("Probe returned an incorrect site response")
    decision = np.zeros(64, dtype=bool)
    if switched.size and not answers[k]:
        # An explicit contradiction invalidates sharing for the entire episode.
        decision[sites] = answers
    else:
        # First occurrences identify all observed groups, including late changes.
        heads = np.ones(8, dtype=bool)
        if switched.size:
            heads[k] = False
        reported = answers[heads]
        decision[groups[: len(reported)]] = reported[:, None]
    return decision


def audit(raw, past):
    """Check all available worlds, both causes, all three rates and seven splits."""
    past = np.asarray(past)
    change = np.asarray(raw["change"])
    if change.ndim != 4 or change.shape[1:] != (3, 2, 64) or not len(change):
        raise ValueError("Expected a nonempty panel of three rates and paired causes")
    n = len(change)
    for key, shape in (
        ("groups", (n, 8, 8)),
        ("fingerprints", (n, 64)),
        ("queries", (n, 3, 2, 7, 8, 2)),
    ):
        x = raw[key]
        if x.shape != shape or x.dtype.kind not in "iu":
            raise ValueError(f"Expected an integer {key} array with shape {shape}")
    for x, shape in (
        (past, (64,)),
        (change, (n, 3, 2, 64)),
        (raw["decision"], (n, 3, 2, 7, 64)),
        (raw["queries"][..., 1], (n, 3, 2, 7, 8)),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "biu"
            or not np.isin(x, (0, 1)).all()
        ):
            raise ValueError(f"Expected binary entries with shape {shape}")
    for w in range(n):
        fingerprints, groups, expected = _layout(w)
        np.testing.assert_array_equal(raw["fingerprints"][w], fingerprints)
        np.testing.assert_array_equal(raw["groups"][w], groups)
        np.testing.assert_array_equal(change[w], expected)
        for rate, cause, split in np.ndindex(3, 2, 7):
            loc = w, rate, cause, split
            result = _replay(
                groups, past, change[w, rate, cause], raw["queries"][loc], split + 1
            )
            if not np.array_equal(raw["decision"][loc], result):
                raise ValueError(f"Incorrect two-wave propagation at {loc}")
