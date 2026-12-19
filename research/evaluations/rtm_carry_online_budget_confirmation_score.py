"""R5473. Score the preregistered binary losses and 464 simultaneous comparisons."""

from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_choices as choices

NAMES, ARMS = choices.NAMES, choices.ARMS
SCHEDULES = choices.f.SCHEDULES
ENVS = choices.risk.ENVS
RATES = choices.prior.base.RATES
WINDOWS = choices.r.gate.direct.WINDOWS
SEEDS = (539901, 539902)
DRAWS = 20000
TARGET = 3.924562571581676e-5
CONTRASTS = tuple((0, c) for c in range(1, 26)) + ((8, 21), (8, 24), (8, 25), (18, 23))


def reduce_panel(conditional, labels, masks):
    if (
        labels.shape != (256, 64)
        or not np.isin(labels, [0, 1]).all()
        or conditional.shape != (2, 2, 2, 256, 64, 26, 2)
        or not np.isfinite(conditional).all()
        or conditional[..., 20, :].any()
        or set(masks) != set(WINDOWS)
    ):
        raise ValueError("Invalid labels, first confirmation, or window schema")
    use = np.stack([masks[n] for n in WINDOWS])
    if use.shape != (6, 256, 64) or use.dtype != bool or not use[0].all():
        raise ValueError("Invalid protection windows")
    gains = np.where(
        labels[None, None, None, :, :, None], conditional[..., 1], conditional[..., 0]
    )
    # environment × family × schedule × error × backbone × method.
    blocks = (
        gains.reshape(2, 2, 2, 2, 4, 32, 64, 26)
        .mean((5, 6))
        .transpose(3, 4, 0, 1, 2, 5)
    )
    mask = use.reshape(6, 2, 128 * 64).transpose(1, 0, 2).astype(float)
    windows = np.einsum(
        "ewn,tujenm->ewtujm", mask, gains.reshape(2, 2, 2, 2, 128 * 64, 26)
    )
    return blocks, windows, mask.sum(-1)


def differences(x):
    if x.shape != (2, 4, 4, 2, 2, 2, 26) or not np.isfinite(x).all():
        raise ValueError("Expected four replications in each family")
    a, b = zip(*CONTRASTS, strict=True)
    return x[..., list(a)] - x[..., list(b)]


def verdict(means, lower, eligible, guards):
    if (
        means.shape != (2, 26)
        or lower.shape != (2, 2, 2, 2, 29)
        or lower.shape != eligible.shape
        or guards.shape != (2, 6, 2, 2, 2, 26)
        or not all(np.isfinite(x).all() for x in (means, lower, guards))
    ):
        raise ValueError("Invalid decision inputs")
    passed = eligible & (lower > 0)
    positives = passed[..., :25].sum((0, 1, 2, 4))
    harm = (guards[:, 1:] < -1e-12).sum((0, 1, 2, 3))
    return {
        "positivePrimary": positives.tolist(),
        "harm": harm.tolist(),
        "pass": bool(
            (positives == 200).all()
            and not harm[:, 0].any()
            and (means[:, 0] > TARGET).all()
        ),
    }


def summarize(samples):
    if len(samples) != 4:
        raise ValueError("Missing panel")
    blocks, totals, counts = zip(*samples, strict=True)
    x = np.stack(blocks, axis=1)
    count = np.sum(counts, axis=0)
    if count.shape != (2, 6) or (count <= 0).any() or not (count[:, 0] == 32768).all():
        raise ValueError("Missing protection window or history")
    guards = np.sum(totals, axis=0) / count[:, :, None, None, None, None]
    np.testing.assert_allclose(x.mean((1, 2)), guards[:, 0], atol=1e-12, rtol=0)
    means = x.mean((0, 1, 2, 3, 4))
    with patch.multiple(choices.prior.partial, SEEDS=SEEDS, DRAWS=DRAWS):
        avg, se, ok, critical = choices.prior.simultaneous(differences(x))
    assert avg.size == 464 and np.isfinite(critical)
    low, high = avg - critical * se, avg + critical * se
    ci = np.stack([avg, low, high], axis=-1).astype(object)
    ci[~ok, 1:] = None
    return {
        "comparisons": CONTRASTS,
        "environments": ENVS,
        "schedules": SCHEDULES,
        "rates": RATES,
        "arms": ARMS,
        "methods": NAMES,
        "windows": WINDOWS,
        "seeds": SEEDS,
        "draws": DRAWS,
        "target": TARGET,
        "means": means.tolist(),
        "critical": critical,
        "counts": count.tolist(),
        "blocks": x.tolist(),
        "guards": guards.tolist(),
        "intervals": ci.tolist(),
        "axes": {
            "blocks": "environment panel family schedule error backbone method",
            "guards": "environment window schedule error backbone method",
            "intervals": "environment schedule error backbone comparison [mean lower upper]",
            "means": "backbone method",
            "harm": "backbone method",
        },
        **verdict(means, low, ok, guards),
    }
