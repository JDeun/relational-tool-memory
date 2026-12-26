"""R9593. Seal all gate decisions, response grids and history routes before scoring."""

import numpy as np
import rtm_repair_memodayselectgain_data as m
from rtm_repair_memodayclausegate_data import decisions
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayreflect_linear import predict
from rtm_repair_memodayresolve_policy import choose
from rtm_repair_memodayselectgain_fit import KEYS, features


def combine(normal, high, use):
    if (
        normal.shape != (8, 3, 16, 16)
        or high.shape != normal.shape
        or use.shape != (3, 16, 16)
        or use.dtype != np.bool_
        or not all(np.isfinite(a).all() for a in (normal, high))
    ):
        raise ValueError("Expected three binary gates and two signed strength grids")
    a, b, c = use

    def path(i, gate=a):
        return np.where(gate, high[i], normal[i, 1])

    candidate = path(0)
    return np.stack(
        (
            candidate,
            normal[0],
            normal[2],
            *(path(i) for i in range(3, 8)),
            candidate[::-1],
            candidate,
            path(0, b),
            path(0, c),
            high[0],
            *normal[3:],
            *high[3:],
            path(1),
            np.where(a, high[0], normal[0]),
            path(4, b),
        )
    )


def report():
    bank = m.read(9587)
    ticks = choose(
        bank["old"], *(bank[k][..., 4, :] for k in ("site", "reply", "prob"))
    )["ticks"]
    hint = decisions(m.read(9586))
    fit = m.read(9590)
    responses = []
    for i in range(2):
        raw = m.read(9591 + i)
        xs = features(raw["x"], raw["neutral"])
        margin = np.stack(
            [predict(x, heads(fit, i), key) for x, key in zip(xs, KEYS, strict=True)]
        ).reshape(2, 16, 16)
        if not np.isfinite(margin).all():
            raise ValueError("Invalid decision margin")
        use = np.stack([*(margin > 0), (hint > 0) | ((hint == 0) & (margin[1] > 0))])
        responses.append(
            {
                "scores": combine(raw["pred"], raw["boost"], use),
                "margin": margin,
                "use": use,
            }
        )
    return {
        "run": 9593,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9586, 9587, 9590, 9591, 9592)],
        "arms": m.ARMS,
        "layout": "Model, path, right/tie/left, context, item. Hard choices except prior. Contrast and plain margins; gates in order contrast, plain, surface with plain fallback. Each disabled path uses its own neutral. Weak uses regular on denial. No answer joins.",
    }, {
        "ticks": ticks,
        **{k: np.stack([row[k] for row in responses]) for k in responses[0]},
    }


if __name__ == "__main__":
    m.io.save(m.file(9593, "policy"), *report())
