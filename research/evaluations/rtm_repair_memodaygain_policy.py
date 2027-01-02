"""R8604. Reread on estimated net improvement with first-view-only features."""

import numpy as np
import rtm_repair_memodaygain_data as data
from rtm_repair_memodaycontext_policy import _days, _signs
from rtm_repair_memodaygain_extra import normalized
from rtm_repair_memodaygain_value import predict
from rtm_repair_memodayselect_policy import (
    SOURCE as ORIGINAL,
)
from rtm_repair_memodayselect_policy import (
    _days_orders,
    readers,
    two,
)

SOURCE = (*ORIGINAL[:21], 0)
RANDOM = 860003


def estimates(raw, first, episodes, name):
    prefix = name + "_gain_"
    weights = {
        k.removeprefix(prefix): v for k, v in episodes.items() if k.startswith(prefix)
    }
    h, f = [raw["single_" + k][128:].astype(np.float64) for k in ("h", "final")]
    u = predict(h, f, first, weights)
    x = np.hstack(
        [normalized(q - weights["center"][i]) for i, q in enumerate((h, f))]
    ) / np.sqrt(2)
    direct = x @ weights["direct"] + weights["intercept"]
    return u, direct


def allocate(single, u):
    if (
        single.shape != (3, 11, 256)
        or u.shape != single.shape + (2,)
        or not np.isfinite(single).all()
        or not np.isfinite(u).all()
    ):
        raise ValueError("Unexpected first-view scores or priorities")
    mask = np.zeros((3, 26, 256), bool)
    mask[:, :22] = two(-u[..., 0][:, SOURCE])
    mask[:, (1, 11)] = False
    mask[:, (16, 17, 24)] = True
    mask[:, 20] = mask[:, 0]
    mask[:, 23] = mask[:, 0]
    mask[:, 15] = two(np.abs(single[:, 0]))
    mask[:, 21] = two(-u[:, 0, :, 1])
    mask[:, 2] = two(np.random.default_rng(RANDOM).random(256))
    return mask


def decisions(single, dual, off, values, pairs, u, direct):
    mask = allocate(single, u)
    if direct.shape != (256,) or not np.isfinite(direct).all():
        raise ValueError("Invalid retrained direct predictions")
    if dual.shape != single.shape or not np.isfinite(dual).all():
        raise ValueError("Invalid paired margins")
    if (
        off.shape != (2, 256, 8)
        or values.shape != (3, 256, 8, 8)
        or not all(np.isfinite(x).all() for x in (off, values))
    ):
        raise ValueError("Invalid base or written logits")
    retain = np.empty_like(mask)
    retain[:, :22] = np.where(mask[:, :22], dual[:, SOURCE], single[:, SOURCE]) >= 0
    retain[:, 22] = direct >= 0
    retain[:, 23] = np.where(mask[:, 23], dual[:, 2], direct) >= 0
    retain[:, 24] = dual[:, 7] >= 0
    retain[:, 25] = single[:, 2] >= 0
    day = np.where(retain[..., None], pairs[:, 0], pairs[:, 1])
    disabled = np.broadcast_to(off[0].argmax(-1)[None, :, None], (3, 256, 32))
    lookup = values.argmax(-1)
    for k in (0, 1, 2, 15, 16, 21):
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


def report():
    orders = data.read(8601)
    pairs = _days(orders["test"], (32, 2))
    signs = _signs(orders["train"], orders["trainY"])
    out = []
    for j, n in enumerate((8602, 8603)):
        raw = data.read(n)
        single, dual = readers(raw, signs)
        gain, direct = estimates(raw, single, orders, data.MODELS[j])
        np.testing.assert_allclose(
            raw["estimate"], gain[:, 0, :, 0], rtol=1e-10, atol=1e-10
        )
        pred, mask = decisions(
            single, dual, raw["off"], raw["values"], pairs, gain, direct
        )
        out.append((pred, mask, single, dual, gain, direct, parity(raw, pred, mask)))
    result = {
        k: np.stack(rows)
        for k, rows in zip(
            ("prediction", "mask", "single", "dual", "utility", "direct", "mismatch"),
            zip(*out, strict=True),
            strict=True,
        )
    }
    result["signs"] = signs
    return {
        "run": 8604,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8601, 8602, 8603)],
        "arms": data.ARMS + data.AUX,
        "timed": data.TIMED,
        "random": RANDOM,
        "layout": "Estimated net gains and error priorities from single-view features only. Two largest gains per eight, stable ties. Exact timed prediction and mask parity checked separately.",
    }, result


if __name__ == "__main__":
    data.io.save(data.file(8604, "policy"), *report())
