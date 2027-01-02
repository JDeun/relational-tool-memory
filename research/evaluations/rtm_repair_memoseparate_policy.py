"""R7948. Freeze paired predictions for separate, merged and ablated memories."""

import numpy as np
import rtm_repair_memoparallel_policy as base
import rtm_repair_memopersist_data as old
import rtm_repair_memoseparate_data as src
from rtm_repair_memocalc_policy import paired, sign

io, PINS = src.io, src.PINS
DEST = src.file(7948, "policy")
RATES, mix = base.RATES, base.mix
PRIOR = (0, 1, 5, 6)
METHODS = (
    "internal",
    "external",
    "constant",
    "early",
    "unpaired",
    "wide",
    "state wide",
    "disabled",
    "ridge",
    "internal neutral",
    "prior internal",
    "prior external",
    "prior wide",
    "prior state wide",
    "drop old",
    "drop recent",
    "drop joint",
)


def _budgets(params):
    # Each slot has four coordinates, a 57-column encoder, and two
    # width-dependent matrices for conditioning and writing.
    if params.dtype.kind not in "iu" or params.min() <= 0:
        raise ValueError("Invalid parameter counts")
    width = (int(params[0]) // 12 - 57) // 2
    if width <= 0:
        raise ValueError("Invalid reader width")
    budget = 12 * (57 + 2 * width)
    expected = [budget] * 5 + [
        budget // 172 * 172,
        budget // (172 + width) * (172 + width),
    ]
    np.testing.assert_array_equal(params, expected)


def _compare(observed, expected):
    np.testing.assert_allclose(observed, expected, atol=0.003, rtol=0)
    # A small logit discrepancy can still flip a displayed pair's vote.
    np.testing.assert_array_equal(
        sign(paired(observed[..., None, :])), sign(paired(expected[..., None, :]))
    )


def validate(r, *, frozen=False):
    shapes = {
        "logits": (3, 64, 2, 2, 2, 2, 8, 2),
        "dropLogits": (3, 64, 2, 2, 2, 2, 3, 2),
        "live": (3, 64, 2, 2, 2, 2, 2),
        "restored": (3, 512, 2),
        "restoredCheck": (3, 512, 2),
        "params": (7,),
        "control": (3, 2, 120, 4),
        "relative": (3, 1024),
        "channelNorm": (3, 1024, 3),
    }
    if not frozen:
        shapes["loss"] = (7, 80)
    if any(r[k].shape != shape for k, shape in shapes.items()):
        raise ValueError("Invalid model outputs")
    errors = (
        "replayError",
        "liveError",
        "restoreError",
        "restoreCheckError",
    )
    if not frozen:
        errors += ("trainError",)
    if any(abs(r[k]).max() > 0.003 for k in errors) or not all(
        np.isfinite(v).all() for v in r.values()
    ):
        raise ValueError("Replay discrepancy")
    _budgets(r["params"])
    if abs(r["relative"]).max() > 0.025001 or r["channelNorm"].min() < 0:
        raise ValueError("Invalid bounded write or channel norm")
    logits = r["logits"]
    for profile in (0, 2):
        np.testing.assert_array_equal(logits[profile, ..., 7, :], logits[1, ..., 7, :])
    internal = logits[..., 0, :]
    _compare(r["live"], internal)
    clean = internal.reshape(3, 64, 2, 4, 2, 2)[:, :, :, [0, 3]]
    for name in ("restored", "restoredCheck"):
        _compare(r[name].reshape(clean.shape), clean)
    return paired(logits), paired(r["dropLogits"])


def policy(d, raw, prior):
    if len(raw) != 2 or prior["margins"].shape != (2, 3, 64, 2, 2, 2, 9):
        raise ValueError("Expected two models and the original nine readers")
    np.testing.assert_array_equal(prior["rates"], RATES)
    weights = mix()
    np.testing.assert_allclose(prior["mix"], weights, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(prior["vote"], sign(prior["margins"]))
    coef, ridge = base.controls(d, prior["coef"])
    rows = []
    for model, r in enumerate(raw):
        main, dropped = validate(r)
        neutral = np.broadcast_to(main[1:2, ..., :1], main[..., :1].shape)
        previous = np.take(prior["margins"][model], PRIOR, axis=-1)
        rows.append(np.concatenate((main, ridge, neutral, previous, dropped), -1))
    margins = np.stack(rows)
    if not np.isfinite(margins).all():
        raise ValueError("Invalid margins")
    vote = sign(margins)
    np.testing.assert_array_equal(
        vote[..., 7:9], prior["vote"][..., 7:9], err_msg="disabled or ridge drift"
    )
    same = d["runs"][:, :2, 1] == d["runs"][:, :2, 2]
    for j in range(2):
        v = vote[:, :, :, j]
        np.testing.assert_array_equal(v[:, :, same[:, j], 0], v[:, :, same[:, j], 1])
        np.testing.assert_array_equal(
            v[:, :, same[:, 1 - j], :, 0], v[:, :, same[:, 1 - j], :, 1]
        )
    return {
        "margins": margins,
        "vote": vote,
        "coef": coef,
        "mix": weights,
        "rates": RATES,
    }


def report():
    d = io.load(src.DEST, PINS[7945])
    np.testing.assert_array_equal(d["profiles"], base.src.TRUST)
    prior = io.load(old.file(7933, "policy"), PINS[7933])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7946)]
    return {
        "run": 7948,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7933, 7945, 7946, 7947)],
        "methods": METHODS,
        "profiles": base.src.TRUST.tolist(),
        "layout": "Development panel reused. Model, trust profile, tool, temporal order, earlier and recent observed versions, reader. Positive votes select the first answer. Neutral repeats the middle profile. Prior paths use R7933. Dropped paths omit one encoded channel at inference.",
    }, policy(d, raw, prior)


if __name__ == "__main__":
    io.save(DEST, *report())
