"""R8298. Verify permission pairs and downstream effects from frozen decisions."""

import numpy as np


def _check_inputs(allow, template, language, base, active, target, general):
    for x, shape in (
        (allow, (128, 2, 2, 5)),
        (base, (128, 2, 2)),
        (active, (128, 2, 2)),
        (general, (120,)),
    ):
        if x.shape != shape or x.dtype.kind != "b":
            raise ValueError("Invalid binary action layout")
    if not (allow[..., 3:] == [True, False]).all():
        raise ValueError("Always/never decisions were changed")
    for x, n, types in ((template, 12, "iu"), (language, 2, "iu"), (target, 2, "biu")):
        if (
            x.shape != (128,)
            or x.dtype.kind not in types
            or not np.isin(x, np.arange(n)).all()
        ):
            raise ValueError("Invalid request metadata")
    sizes = np.zeros((2, 12), int)
    np.add.at(sizes, (language, template), 1)
    if (sizes[0] != sizes[1]).any() or not np.isin(sizes, (5, 6)).all():
        raise ValueError("Mismatched bilingual families")
    return 2 * sizes.sum(axis=0)


def _perturbations(ids, kl, mask):
    shape = mask.shape[1:]
    if (
        ids.shape != (*shape, 2)
        or ids.dtype.kind not in "iu"
        or (ids < 0).any()
        or kl.shape != shape
        or kl.dtype.kind != "f"
        or not np.isfinite(kl).all()
        or (kl < 0).any()
    ):
        raise ValueError("Invalid token comparison or KL divergence")
    first, second = ids.reshape(-1, 2).T
    writes = mask.reshape(len(mask), -1)
    counts = writes[:, first != second].sum(axis=1)
    # Keep blocked prompts in the denominator and assign them zero divergence.
    means = np.array([(row * kl.ravel()).mean(dtype=np.float64) for row in writes])
    return counts, means


def _interval(by_template, sizes):
    draws = np.random.default_rng(829304).integers(12, size=(4096, 12))
    weights = np.zeros((len(draws), 12), np.int64)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    gap = by_template[:, :1, 2] - by_template[:, 1:3, 2]
    samples = (weights @ gap) / (weights @ sizes)[:, None]
    return np.percentile(samples, [2.5, 97.5], axis=0).T


def check(
    allow,
    template,
    language,
    base,
    active,
    target,
    top,
    kl,
    general,
    ordinary_top,
    ordinary_kl,
    z,
):
    """Reconstruct all per-backbone counts, paired intervals and decision gates."""
    allow, template, language, base, active, target, general = map(
        np.asarray, (allow, template, language, base, active, target, general)
    )
    sizes = _check_inputs(allow, template, language, base, active, target, general)
    # Code each ordered pair by the two decisions (enabled, revoked).
    # A correct pair is code 2. Index the three separate events by code.
    code = allow[:, :, 1].astype(int) * 2 + allow[:, :, 0]
    events = np.array([[0, 1, 0], [0, 0, 0], [1, 1, 1], [1, 0, 0]])
    family = np.zeros((2, 12, 5, 4), np.int64)
    for i, (lang, group) in enumerate(zip(language, template, strict=True)):
        family[lang, group, :, :3] += events[code[i]].sum(axis=0)
        family[lang, group, :, 3] += (code[i, 0] == 2) & (code[i, 1] == 2)
    by_template = family.sum(axis=0)
    counts = by_template.sum(axis=0)
    delta = (counts[0, 2] - counts[1:3, 2]) / sizes.sum()
    interval = _interval(by_template, sizes)
    improved = (
        (counts[0, :3] >= [244, 244, 231]).all()
        and (delta >= 0.05).all()
        and (interval[:, 0] > 0).all()
    )

    # Enabled rows can only gain or lose correctness where the two paths differ.
    ok_on = active[:, :, 1] == target[:, None]
    ok_off = base[:, :, 1] == target[:, None]
    blocked = (code < 2).reshape(-1, 5)
    lost = blocked[(ok_on & ~ok_off).ravel()].sum(axis=0)
    saved = blocked[(ok_off & ~ok_on).ravel()].sum(axis=0)
    changes, divergence = _perturbations(
        np.asarray(top), np.asarray(kl), (code % 2 == 1).transpose(2, 0, 1)
    )
    ordinary_changes, ordinary_divergence = _perturbations(
        np.asarray(ordinary_top), np.asarray(ordinary_kl), general[None]
    )
    preserved = (
        max(lost[0], changes[0]) <= 2
        and ordinary_changes[0] <= 1
        and max(divergence[0], ordinary_divergence[0]) <= 0.01
    )
    result = {
        "counts": counts,
        "byLanguage": family.sum(axis=1),
        "byTemplate": by_template,
        "correct": ok_on.sum() - lost + saved,
        "lost": lost,
        "changes": changes,
        "kl": divergence,
        "generalChanges": ordinary_changes.reshape(()),
        "generalKL": ordinary_divergence.reshape(()),
        "delta": delta,
        "interval": interval,
        "improved": np.asarray(improved),
        "preserved": np.asarray(preserved),
        "passed": np.asarray(improved and preserved),
    }
    for name, expected in result.items():
        actual = np.asarray(z[name])
        if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
            raise AssertionError(f"Unexpected shape or type for {name}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, expected, atol=1e-12, rtol=0, err_msg=name
            )
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=name)
    return result
