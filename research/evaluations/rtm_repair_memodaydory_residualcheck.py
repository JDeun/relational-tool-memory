"""Post-seal audit of paired linear corrections and the RTM output diagnostic."""

import numpy as np


def _counts(plain, adjusted, strong):
    """Regenerate the physical pair layout only for post-seal scoring."""
    rng = np.random.default_rng(976001)
    fixed = np.arange(8) // 4
    rng.shuffle(fixed)
    flips = rng.integers(2, size=16).reshape(8, 2)
    layout = np.arange(32)
    rng.shuffle(layout)
    hits, corrected, harmed = np.zeros((3, 3, 3, 2), dtype=np.int64)
    previous = np.zeros(3, dtype=np.int64)
    for pos, code in enumerate(layout):
        context, variant = divmod(int(code), 4)
        kind = variant // 2
        for side in (0, 1):
            truth = fixed[context] == 0 if kind else flips[context, 0] == side
            before = (plain[:, 1:, pos, side] > 0) == truth
            after = (adjusted[:, :, pos, side] > 0) == truth
            hits[:, :, kind] += after
            corrected[:, :, kind] += after & ~before
            harmed[:, :, kind] += before & ~after
            previous += (strong[:, pos, side] > 0) == truth
    return {
        "hits": hits.sum(-1),
        "byType": hits,
        "priorEnhanced": previous,
        "corrected": corrected,
        "harmed": harmed,
    }


def _errors(plain, adjusted, strong):
    # The two direct coefficients have absolute sum 2, the base coefficients 1.
    # This bound applies to adjacent reconstructions, not to the physical RTM.
    change = np.abs(np.diff(plain, axis=0)).max(axis=(-2, -1))
    bound = change[:, :1] + 2 * change[:, 1:]
    step = np.abs(np.diff(adjusted, axis=0)).max(axis=(-2, -1))
    if (step > bound + 1e-12).any():
        raise ValueError("Adjacent reconstructions exceed their error bound")
    error = np.abs(adjusted - strong).max(axis=(-2, -1))
    signs = adjusted > 0
    flips = (signs != (strong > 0)).sum(axis=(-2, -1))
    return {
        "maxError": error,
        "flips": flips,
        "nearZero": (np.abs(adjusted) <= 0.002).sum(axis=(-2, -1)),
        "stepError": step,
        "stepFlips": (signs[1:] != signs[:-1]).sum(axis=(-2, -1)),
        "bound": bound,
        "matchedDirect": ((error <= 0.002) & (flips == 0)).all(axis=0)[:2],
    }


def check(original, compact, amended, metrics):
    """Verify reconstructed margins, physical comparisons and paired outcomes."""
    for x, shape, dtype in (
        (original, (7, 8, 4, 2), np.float32),
        (compact, (2, 4, 8, 4, 2), np.float32),
        (amended, (3, 3, 8, 4, 2), np.float64),
    ):
        if x.shape != shape or x.dtype != dtype or not np.isfinite(x).all():
            raise ValueError("Invalid paired margin archive")
    plain = np.vstack((original[None, :4], compact)).reshape(3, 4, 32, 2).astype(float)
    strong = original[4:].reshape(3, 32, 2).astype(float)
    adjusted = amended.reshape(3, 3, 32, 2)
    expected = np.empty_like(adjusted)
    for i, j in ((0, 1), (1, 0)):
        expected[..., i] = (
            1.5 * plain[:, 1:, :, i]
            - 0.5 * plain[:, 1:, :, j]
            - 0.5 * plain[:, :1, :, i]
            + 0.5 * plain[:, :1, :, j]
        )
    np.testing.assert_allclose(adjusted, expected, atol=1e-12, rtol=0, equal_nan=False)
    np.testing.assert_array_equal(adjusted > 0, expected > 0)
    errors = _errors(plain, adjusted, strong)
    for key, value in {**errors, **_counts(plain, adjusted, strong)}.items():
        saved = np.asarray(metrics[key])
        if saved.shape != value.shape or saved.dtype.kind != value.dtype.kind:
            raise ValueError(f"Invalid {key} layout")
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                saved, value, atol=1e-12, rtol=0, equal_nan=False
            )
        else:
            np.testing.assert_array_equal(saved, value)
    return {
        "reproduced": True,
        "maxFormulaError": float(np.abs(expected - adjusted).max()),
        "matchedDirect": errors["matchedDirect"].tolist(),
    }
