"""R8588. Freeze which two requests will be reread before applying second scores."""

import numpy as np
import rtm_repair_memodayselect_data as data
from rtm_repair_memodaycontext_policy import _days, _ridge, _signs

# Map the 22 interventions to internal, matched, F, H, MLP, proxy, frozen and ridges.
SOURCE = (0, 0, 0, 3, 4, 7, 8, 9, 10, 6, 2, 0, 0, 0, 0, 0, 0, 2, 5, 1, 2, 2)
DIRECT = (*range(3, 11), 19)
RANDOM = 858403


def readers(raw, signs):
    def concatenate(key, prefix):
        values = raw[key]
        if values.shape != (3, 7, 256) or not np.isfinite(values).all():
            raise ValueError("Expected seven finite margins per seed")
        kernels = np.concatenate(
            [_ridge(raw[prefix + k], signs) for k in ("h", "final")]
        )
        return np.concatenate([values, np.broadcast_to(kernels, (3, 4, 256))], axis=1)

    return concatenate("single", "single_"), concatenate("dual", "")


def two(scores):
    """Lower scores receive the two slots. Preserve arrival order for ties."""
    groups = scores.reshape(*scores.shape[:-1], 32, 8)
    ix = np.argsort(groups, axis=-1, kind="stable")[..., :2]
    out = np.zeros(groups.shape, dtype=bool)
    np.put_along_axis(out, ix, True, axis=-1)
    return out.reshape(scores.shape)


def allocate(single):
    if single.shape != (3, 11, 256) or not np.isfinite(single).all():
        raise ValueError("First-view margins must cover all 256 notices")
    mask = two(np.abs(single[:, SOURCE]))
    mask[:, (1, 11, 21)] = False
    mask[:, (16, 17)] = True
    mask[:, 20] = mask[:, 0]
    mask[:, 15] = two(-np.abs(single[:, 0]))
    mask[:, 2] = two(np.random.default_rng(RANDOM).random(256))
    return mask


def decisions(single, dual, off, values, pairs):
    mask = allocate(single)
    if dual.shape != single.shape or not np.isfinite(dual).all():
        raise ValueError("Invalid paired margins")
    if (
        off.shape != (2, 256, 8)
        or values.shape != (3, 256, 8, 8)
        or not all(np.isfinite(x).all() for x in (off, values))
    ):
        raise ValueError("Invalid base or written logits")
    retain = np.where(mask, dual[:, SOURCE], single[:, SOURCE]) >= 0
    day = np.where(retain[..., None], pairs[:, 0], pairs[:, 1])
    disabled = np.broadcast_to(off[0].argmax(-1)[None, :, None], (3, 256, 32))
    lookup = values.argmax(-1)
    for k in (0, 1, 2, 15, 16):
        day[:, k] = np.take_along_axis(lookup, day[:, k], axis=2)
    day[:, 11] = disabled
    day[:, 12] = np.where(retain[:, 0, :, None], disabled, day[:, 0])
    day[:, 13] = np.where(retain[:, 0, :, None], day[:, 0], disabled)
    return day, mask


def parity(raw, pred, mask):
    np.testing.assert_array_equal(raw["selected"], mask[:, 0], strict=True)
    orders = _days_orders(raw["timedOrder"])
    p = np.arange(256)
    expected = (
        pred[0, list(data.TIMED)][:, p, orders].reshape(4, 32, 8).transpose(1, 0, 2)
    )
    chosen = mask[0, list(data.TIMED)].reshape(4, 32, 8).transpose(1, 0, 2)
    if raw["timedMask"].shape != expected.shape or raw["timedMask"].dtype != bool:
        raise ValueError("Expected one reread indicator per timed request")
    return np.stack(
        [
            (_days(raw["timedPred"], expected.shape) != expected).sum((0, 2)),
            (raw["timedMask"] != chosen).sum((0, 2)),
        ]
    )


def _days_orders(orders):
    expected = np.random.default_rng(858404).permutation(np.tile(np.arange(32), 8))
    np.testing.assert_array_equal(orders, expected.reshape(32, 8), strict=True)
    return orders.reshape(-1)


def report():
    orders = data.read(8585)
    pairs = _days(orders["test"], (32, 2))
    signs = _signs(orders["train"], orders["trainY"])
    out = []
    for n in (8586, 8587):
        raw = data.read(n)
        single, dual = readers(raw, signs)
        pred, mask = decisions(single, dual, raw["off"], raw["values"], pairs)
        out.append((pred, mask, single, dual, parity(raw, pred, mask)))
    result = {
        k: np.stack(rows)
        for k, rows in zip(
            ("prediction", "mask", "single", "dual", "mismatch"),
            zip(*out, strict=True),
            strict=True,
        )
    }
    result["signs"] = signs
    return {
        "run": 8588,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8585, 8586, 8587)],
        "arms": data.ARMS,
        "timed": data.TIMED,
        "random": RANDOM,
        "layout": "First margin alone determines the two rereads per eight. Prediction by model, seed, arm, displayed text and order. Mask by same first four axes. Timing mismatch counts by outcome then mask.",
    }, result


if __name__ == "__main__":
    data.io.save(data.file(8588, "policy"), *report())
