"""R8618. Freeze voluntary second reads before scoring new orders."""

import numpy as np
import rtm_repair_memodaystop_data as data
from rtm_repair_memodaycontext_policy import _days, _signs
from rtm_repair_memodaygain_policy import SOURCE, estimates
from rtm_repair_memodayselect_policy import _days_orders, readers, two

RANDOM = 861403
CUTOFF = 0.30


def allocate(single, u):
    if (
        single.shape != (3, 11, 256)
        or u.shape != single.shape + (2,)
        or not np.isfinite(single).all()
        or not np.isfinite(u).all()
    ):
        raise ValueError("Invalid priorities or first-view scores")
    gain = u[..., 0]
    fixed = two(-gain[:, 0])
    optional = fixed & (gain[:, 0] > CUTOFF)
    count = optional.reshape(3, 32, 8).sum(-1)
    priorities = -gain[:, SOURCE].copy()
    priorities[:, 2] = np.random.default_rng(RANDOM).random(256)
    priorities[:, 15] = abs(single[:, 0])
    priorities[:, 21] = -u[:, 0, :, 1]
    places = np.argsort(priorities.reshape(3, 22, 32, 8), axis=-1, kind="stable")[
        ..., :2
    ]
    selected = np.zeros((3, 22, 32, 8), bool)
    np.put_along_axis(selected, places, np.arange(2) < count[:, None, :, None], axis=-1)
    mask = np.zeros((3, 26, 256), bool)
    mask[:, :22] = selected.reshape(3, 22, 256)
    mask[:, (1, 11)] = False
    mask[:, (16, 17)] = True
    mask[:, 20] = mask[:, 23] = optional
    mask[:, 24] = fixed
    mask[:, 25] = two(-gain[:, 2]) & (gain[:, 2] > CUTOFF)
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
    retain[:, 24] = np.where(mask[:, 24], dual[:, 0], single[:, 0]) >= 0
    retain[:, 25] = np.where(mask[:, 25], dual[:, 2], single[:, 2]) >= 0
    day = np.where(retain[..., None], pairs[:, 0], pairs[:, 1])
    disabled = np.broadcast_to(off[0].argmax(-1)[None, :, None], (3, 256, 32))
    lookup = values.argmax(-1)
    for k in (0, 1, 2, 15, 16, 21, 24):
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
    orders = data.read(8615)
    pairs = _days(orders["test"], (32, 2))
    signs = _signs(orders["train"], orders["trainY"])
    out = []
    for j, n in enumerate((8616, 8617)):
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
        "run": 8618,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8615, 8616, 8617)],
        "arms": data.ARMS + data.AUX,
        "timed": data.TIMED,
        "random": RANDOM,
        "threshold": CUTOFF,
        "layout": "Estimated net gains and error priorities from single-view features only. Strictly above 0.30, at most two per eight with stable ties. Count-matched controls are given the number chosen by RTM. Exact timed prediction and mask parity checked separately.",
    }, result


if __name__ == "__main__":
    data.io.save(data.file(8618, "policy"), *report())
