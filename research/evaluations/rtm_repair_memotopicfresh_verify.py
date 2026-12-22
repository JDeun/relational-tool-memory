"""R8103. Independently replay decisions, paired intervals and audit repairs."""

import numpy as np


def _decide(score):
    if (
        score.shape != (2, 32, 4, 16)
        or score.dtype != np.float64
        or not np.isfinite(score).all()
    ):
        raise ValueError("Expected finite signed scores for four presentations")
    a, b, c, d = np.moveaxis(score, 2, 0)
    first, second = a + c, b + d
    contrast = first - second
    seven = np.empty((*score.shape, 3), bool)
    seven[..., 0] = score > 0
    seven[:, :, ::2, :, 1] = (first > 0)[:, :, None]
    seven[:, :, 1::2, :, 1] = (second > 0)[:, :, None]
    seven[:, :, ::2, :, 2] = (contrast > 0)[:, :, None]
    seven[:, :, 1::2, :, 2] = (contrast <= 0)[:, :, None]
    order = np.random.default_rng(809803).permutation(32).tolist()
    selected = np.zeros_like(contrast, dtype=bool)
    for m, col in np.ndindex(2, 16):
        ranked = sorted(order, key=np.abs(contrast[m, :, col]).__getitem__)
        selected[m, ranked[:8], col] = True
    return contrast, 6 + seven, selected


def _inference(wins):
    counts = wins.sum(1, dtype=np.int64)
    draws = np.random.default_rng(809802).integers(32, size=(4096, 32))
    # Matrix rows count the multiplicity of each provider in one resample.
    codes = draws + 32 * np.arange(len(draws))[:, None]
    weights = np.bincount(codes.ravel(), minlength=4096 * 32).reshape(4096, 32)
    totals = weights @ wins[..., 2].astype(np.int64)

    def gap(v):
        controls = np.stack((v[..., 1], v[..., 2], v[..., 6:].max(-1)), axis=-1)
        return v[..., :1] - controls

    lead = gap(counts[..., 2])
    interval = np.percentile(gap(totals), (2.5, 97.5), axis=1).transpose(1, 2, 0) / 32
    independent, pooled, slot = counts[:, 0].T
    improved = (slot >= 24) & (slot >= independent + 4) & (slot >= pooled + 2)
    internal = (
        improved
        & (lead >= 2).all(1)
        & (slot > counts[:, 3:6, 2].max(1))
        & (interval[..., 0] > 0).all(1)
    )
    return {
        "counts": counts,
        "delta": lead / 32,
        "interval": interval,
        "improved": improved,
        "internal": internal,
    }


def _targets(d):
    rows = d["rows"]
    if rows.shape != (128,) or rows.dtype.kind not in "iu":
        raise ValueError("Expected 128 presentation indices")
    expected = np.arange(256, 512).reshape(32, 8)[:, 4:]
    rows = rows.reshape(32, 4)
    np.testing.assert_array_equal(np.sort(rows, axis=1), expected)
    np.testing.assert_array_equal(rows[:, :1] ^ np.arange(4), rows)
    target = d["target"][rows, 1]
    if not np.isin(target, (6, 7)).all():
        raise ValueError("Expected six or seven on the preferred lane")
    first = target[:, 0]
    if "allowed" in d:
        lane = d["target"][rows, 0]
        if "keys" in d:
            np.testing.assert_array_equal(lane, d["keys"][rows, 3])
        approved = d["allowed"][rows, lane, 6]
        np.testing.assert_array_equal(approved, target == 7)
    np.testing.assert_array_equal(target, np.stack((first, 13 - first) * 2, axis=1))
    return target


def _grade(d, amount, selected):
    target = _targets(d)
    wins = (amount == target[None, :, :, None, None]).all(2)
    receipt = np.where(selected, target[None, :, 0, None] == 7, -1)
    # A verified first amount and its complement resolve both presentations.
    fixed = wins[..., 2] | selected
    expectation = 32 - (~wins[..., 2]).sum(1) * (24 / 32)
    total = fixed.sum(1)
    audit = (total[:, 0] >= expectation[:, 0] + 2) & (
        total[:, 0] >= total[:, 6:].max(1) + 2
    )
    return {
        "receipt": receipt,
        "wins": wins,
        "fixed": fixed,
        "expectation": expectation,
        "audit": audit,
        **_inference(wins),
    }


def _match(actual, expected, name):
    if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
        raise ValueError(f"Incorrect {name} shape or dtype")
    if expected.dtype.kind == "f":
        if actual.dtype != np.float64 or not np.isfinite(actual).all():
            raise ValueError(f"Expected finite float64 {name}")
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, err_msg=name)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=name)


def verify(d, y, z):
    contrast, amount, selected = _decide(y["score"])
    for name, expected in (
        ("contrast", contrast),
        ("amount", amount),
        ("selected", selected),
    ):
        _match(y[name], expected, name)
    result = _grade(d, amount, selected)
    for name, expected in result.items():
        _match(z[name], expected, name)
    return result


def report(*, save=False):
    import rtm_repair_memotopicfresh_data as p

    result = verify(
        p.io.load(p.DEST, p.PINS[8098]),
        p.io.load(p.file(8101, "policy"), p.PINS[8101]),
        p.io.load(p.file(8102, "score"), p.PINS[8102]),
    )
    meta = {
        "run": 8103,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8098, 8101, 8102)],
        "layout": "Replay both presentation orders, constrained assignments, paired resampling with a fresh best direct method per draw, and eight rechecks per selector.",
    }
    if save:
        p.io.save(p.file(8103, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
