"""R6749 and R6752. Reconstruct directed history exchanges from frozen decisions."""

import numpy as np
import rtm_repair_allswap_score as src
import rtm_repair_crossbody_score as original

io, PINS = src.io, src.PINS


def replay(sign, active, edge):
    """Grade every donor against the recipient's probabilities, one model at a time."""
    gates, styles = active.shape[:2]
    if (
        (gates, styles) not in ((4, 4), (5, 8))
        or active.shape != (gates, styles, 2, 48)
        or active.dtype.kind != "b"
        or not active[-2].all()
        or active[-1].any()
        or sign.shape != (2, 7, styles, 2, 48, 4, 2, 16)
        or not np.isin(sign, [-1, 0, 1]).all()
        or edge.shape != (48, 4, 2, 16)
        or not np.isfinite(edge).all()
        or abs(edge).max() > 1 + 1e-12
    ):
        raise ValueError("Invalid signed choices, masks or recipient law")
    for h in (0, 6):
        if (sign[:, h] != sign[:, h, ..., :1]).any():
            raise ValueError("History-free responses vary with donor")
    out = np.empty((2, gates, 7, 4, 2, 2, 8, 8, 4))
    for gate, mask in enumerate(active):
        votes = np.where(mask[..., None, None, None], sign, sign[:, :1])
        for parity in (0, 1):
            repair = votes[:, :, :, 0, ..., parity::2]
            text = votes[:, :, :, 1, ..., parity::2]
            for recipient in range(8):
                # Input law is fixed by this recipient, even if the donor is different.
                path = 2 * recipient + parity
                positive = (1.0 + edge[..., path, None]) / 2
                chance = np.where(repair > 0, positive, 1 - positive)
                chance[repair == 0] = 0.5
                reward = 0.4 + 0.4275 * chance.mean((2, 3))
                own = reward[..., recipient, None]
                flips = (text != text[..., recipient, None]).mean((2, 3))
                row = out[:, gate, ..., parity, recipient, :, :]
                row[..., 0] = own
                row[..., 1] = reward
                row[..., 2] = own - reward
                row[..., 3] = flips
    return out


def _error(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("Missing directed comparisons")
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)
    return abs(actual - expected)


def controls(table, own):
    """The diagonal and all history-free controls must give exactly zero change."""
    gates = table.shape[2]
    if (
        table.shape != (2, 2, gates, 7, 4, 2, 2, 8, 8, 4)
        or gates not in (4, 5)
        or own.shape != (2, 2, gates, 7, 4, 2, 16)
        or not np.isfinite(table).all()
    ):
        raise ValueError("Invalid table or original path scores")
    diag = np.arange(8)
    for null in (
        table[:, :, -1],
        table[:, :, :, 0],
        table[:, :, :, 6],
        table[..., diag, diag, :],
    ):
        np.testing.assert_array_equal(null[..., 2:], 0)
        np.testing.assert_array_equal(null[..., 0], null[..., 1])
    np.testing.assert_array_equal(table[..., 3], table[..., 3].swapaxes(-1, -2))
    original_paths = np.stack([own[..., ::2], own[..., 1::2]], axis=-2)
    expected = np.broadcast_to(original_paths[..., None], table.shape[:-1])
    return _error(table[..., 0], expected).reshape(2, -1).max(1)


def paired(table, pair, metric):
    """Extract the original R6745 recipient paths in both directions."""
    if (
        pair.shape != (2, 4, 2)
        or pair.dtype.kind not in "iu"
        or not np.array_equal(np.sort(pair.ravel()), np.arange(16))
        or not (pair % 2 == np.arange(2)[:, None, None]).all()
        or metric.shape != (2, 2, 4, 7, 4, 2, 16, 4)
    ):
        raise ValueError("Invalid R6745 reference")
    saved = np.empty_like(metric, dtype=float)
    for p, q in pair.reshape(8, 2):
        saved[..., p, :] = table[..., p % 2, p // 2, q // 2, :]
        saved[..., q, :] = table[..., q % 2, q // 2, p // 2, :]
    return _error(saved, metric).reshape(2, -1, 4).max(1)


def report(held=False):
    sources = {6596, 6598}

    def load(n, group, label):
        sources.add(n)
        f = io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{group}-{label}.json"
        return io.load(f, PINS[n])

    number, label = (6751, "held-score") if held else (6748, "score")
    sources.add(number)
    table = io.load(src.file(number, label), PINS[number])["table"]
    edge = original.targets(load(6672, "crossbody", "data"))[0]
    if held:
        frozen = load(6741, "gatehold", "freeze")
        masks = frozen["active"]
        metric = load(6742, "gatehold", "score")["metric"]
        if metric.shape != (2, 2, 5, 7, 8, 4, 2, 16, 4):
            raise ValueError("Wrong held reference")
        own = metric[..., 0].mean(4)
    else:
        masks = load(6677, "crossbody", "policy")["active"][:, :, 14:18]
        metric = load(6678, "crossbody", "score")["metric"]
        if metric.shape != (2, 2, 4, 7, 18, 4, 2, 16, 4):
            raise ValueError("Wrong original reference")
        own = metric[:, :, :, :, 14:18, ..., 0].mean(4)
    out = {"ownError": controls(table, own)}
    errors = []
    for j, name in enumerate(("qwen", "gemma")):
        if held:
            sign = frozen["sign"][j]
        else:
            margin = load(6675 + j, "crossbody", "apply-" + name)["margin"][:, :, 14:18]
            if not np.isfinite(margin).all():
                raise ValueError("Nonfinite frozen margins")
            sign = np.sign(margin).astype(np.int8)
            del margin
        expected = replay(sign, masks[j], edge)
        errors.append(_error(table[j], expected).reshape(-1, 4).max(0))
    out["metricError"] = np.stack(errors)
    if not held:
        base = load(6745, "swapcheck", "score")
        out["pairError"] = paired(table, base["pair"], base["metric"])
    return {
        "run": number + 1,
        "registration": src.REG,
        "sources": [PINS[n] for n in sorted(sources)],
        "layout": (
            "Maximum discrepancies by model and metric for all directed pairs. "
            "Own reward is checked against the original grades by model. "
            "The initial four styles also reproduce both directions of R6745. "
            "Diagonals, disabled gates and history-free controls require exact null effects."
        ),
    }, out


if __name__ == "__main__":
    io.save(src.file(6749, "verify"), *report())
