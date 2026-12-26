"""R8340. Independent paired-expression audit of the thirteen rule readers."""

import numpy as np


def check(success, group, near, z):
    """Reconstruct one backbone's statistics and verify the archived fields."""
    success, group, near = map(np.asarray, (success, group, near))
    if success.shape != (128, 13) or success.dtype.kind != "b":
        raise ValueError("Expected thirteen binary successes per request")
    if group.shape != (128,) or group.dtype.kind not in "iu":
        raise ValueError("Invalid expression group indices")
    if not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8)):
        raise ValueError("Expected eight requests per expression group")
    if near.shape != (128,) or near.dtype.kind != "b":
        raise ValueError("Expected a binary nearest-rule indicator")
    if not (np.bincount(group[near].astype(int), minlength=16) == 2).all():
        raise ValueError("Expected two nearest-rule cases per group")

    near_counts = np.stack([success[near].sum(0), success[~near].sum(0)])
    counts = near_counts.sum(axis=0)
    # Keep the signed lead over each of the twelve rivals until all copies
    # of each bilingual family have been pooled in a bootstrap replicate.
    families = np.stack([success[group % 8 == i].sum(0) for i in range(8)])
    leads = families[:, :1] - families[:, 1:]

    def reduce_leads(totals):
        best_gap = totals[..., 6:].min(axis=-1, keepdims=True)
        return np.concatenate((totals[..., :6], best_gap), axis=-1) / 128

    draws = np.random.default_rng(833204).integers(8, size=(4096, 8))
    sample = reduce_leads(leads[draws].sum(axis=1))
    interval = np.percentile(sample, [2.5, 97.5], axis=0).T
    delta = reduce_leads(leads.sum(axis=0))
    passed = (delta >= 0.02) & (interval[:, 0] > 0)
    result = {
        "counts": counts,
        "nearCounts": near_counts,
        "delta": delta,
        "interval": interval,
        "improved": np.asarray(passed[1:5].all()),
        "internal": np.asarray(passed[1:].all()),
    }
    for key, expected in result.items():
        actual = np.asarray(z[key])
        if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
            raise AssertionError(f"Invalid shape or dtype for {key}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, expected, atol=1e-12, rtol=0, err_msg=key
            )
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=key)
    return result
