"""Post-hoc R9012 fixed-order cost and exit-policy diagnostic. No extrapolation."""

import numpy as np
import rtm_repair_memodaypacked_data as data


def sustained(advantage):
    """First block end ahead of a control and ahead at every later block end."""
    a = np.asarray(advantage)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError("Need a finite nonempty vector of paired advantages")
    behind = np.flatnonzero(a <= 0)
    first = behind[-1] + 1 if behind.size else 0
    return 32 * (int(first) + 1) if first < len(a) else None


def measure(raw, prob, target, official):
    p = np.maximum(prob, 1 - prob)
    aligned = (p[1, :, :, None] >= 0.6) & (np.abs(raw["mid"][4]) >= 0.75)
    eq = np.testing.assert_array_equal
    eq(prob[0] > 0.5, prob[1] > 0.5)
    eq(aligned, raw["early"][0])
    eq(raw["mid"][0], raw["mid"][4])
    # With matched source and exit, every needed score should already be present.
    for a, b in ((0, 4), (2, 5)):
        assert not np.any((~aligned) & raw["early"][b].astype(bool))
        eq(np.where(aligned, raw["mid"][b], raw["score"][b]), raw["score"][a])
    hits = (raw["pred"] == target).reshape(6, 32, 32).sum(-1).cumsum(-1)
    ms = raw["wallMs"].reshape(6, 32, 32).sum(-1).cumsum(-1)
    joules = np.diff(raw["mJ"], axis=-1)[..., 0].cumsum(-1) / 1000
    for k in (1, 2, 3, 5):
        ms[k] += raw["setupMs"][1, 0]
        joules[k] += np.diff(raw["setupMJ"][1, 0])[0] / 1000
    rate = 1000 * hits / ms
    unit = joules / hits
    for k, val in zip(
        ("hits", "wallMs", "goodput", "joulesPerCorrect"),
        (hits, ms, rate, unit),
        strict=True,
    ):
        np.testing.assert_allclose(val[:, 7::8], official[k], rtol=1e-12, atol=0)
    return {
        "firstSustained": {
            data.ARMS[k]: [sustained(cost[k] - cost[1]) for cost in (ms, -rate, unit)]
            for k in (0, 2, 3, 4, 5)
        },
        "setupFirstMs": raw["setupMs"][1, 0].item(),
        "setupMedianJ": np.median(
            np.diff(raw["setupMJ"], axis=-1)[..., 0] / 1000, axis=1
        ).tolist(),
        "setupMedianMiB": (np.median(raw["setupPeak"], axis=1) / 2**20).tolist(),
        "servingMiB": (raw["peakExtra"].max(axis=(1, 2, 3)) / 2**20).tolist(),
        "changedFromInternal": (raw["pred"][1] != raw["pred"]).sum((1, 2, 3)).tolist(),
    }


if __name__ == "__main__":
    target = data.labels(data.read(9007)["seeds"])
    p = data.read(9008)["prob"]
    official = data.read(9012)
    for m in range(2):
        print(
            data.MODELS[m],
            measure(
                data.read(9009 + m), p, target, {k: v[m] for k, v in official.items()}
            ),
        )
