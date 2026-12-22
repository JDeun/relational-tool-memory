"""R7921. Freeze the predictions for all audit profiles before scoring."""

import numpy as np
import rtm_repair_memoparallel_data as src
import rtm_repair_memoparallel_direct as direct
from rtm_repair_memocalc_policy import paired, sign
from rtm_repair_memoreviseorder_policy import RATES, law

io, PINS = src.io, src.PINS
DEST = src.file(7921, "policy")
METHODS = (
    "internal",
    "external",
    "constant",
    "direct",
    "static",
    "wide",
    "state wide",
    "disabled",
    "ridge",
)


def mix():
    """Map two independent twelve-audit counts to the three input profiles."""
    i, j = np.indices((13, 13))
    select = np.stack((i - j >= 2, abs(i - j) < 2, j - i >= 2), axis=-1)
    weight = np.einsum(
        "ir,jr,ijp->rp", law(12, RATES[:, 0]), law(12, RATES[:, 1]), select
    )
    np.testing.assert_allclose(weight.sum(1), 1, atol=1e-12, rtol=0)
    return weight


def controls(d, frozen_coef=None):
    if (
        d["trainKey"].shape != (1024, 3, 19)
        or d["trainTrust"].shape != (4, 1024, 2)
        or d["trainMass"].shape != (4, 1024, 2)
        or d["testKey"].shape != (64, 2, 2, 2, 2, 3, 19)
    ):
        raise ValueError("Invalid ridge training or evaluation layout")
    coef = direct.ridge(
        np.tile(d["trainKey"], (4, 1, 1)),
        d["trainTrust"].reshape(-1, 2),
        d["trainMass"].reshape(-1, 2),
    )
    if frozen_coef is not None:
        # The refit checks training integrity across BLAS implementations.
        # Use only the exact recorded vector to predict the new panel.
        if np.shape(frozen_coef) != coef.shape:
            raise ValueError("Invalid frozen coefficients")
        np.testing.assert_allclose(
            coef, frozen_coef, atol=1e-10, rtol=1e-10, err_msg="coef"
        )
        coef = frozen_coef
    key = d["testKey"].reshape(-1, 3, 19)
    pred = np.stack(
        [
            direct.predict(key, np.broadcast_to(profile, (len(key), 2)), coef)
            for profile in src.TRUST
        ]
    ).reshape(3, 64, 2, 2, 2, 2)
    np.testing.assert_allclose(pred[..., 0], -pred[..., 1], atol=1e-12, rtol=0)
    return coef, (pred[..., :1] - pred[..., 1:]) / 2


def _budgets(params):
    # The static reader has a 1891-parameter selector, a 19x8 encoding
    # and two width-by-eight projections. Routing adds 8*width+24+1.
    if params.dtype.kind not in "iu" or params.min() <= 0:
        raise ValueError("Invalid parameter counts")
    width = (int(params[4]) - 2043) // 16
    if width <= 0:
        raise ValueError("Invalid reader width")
    budget = 2068 + 24 * width
    expected = [
        budget,
        budget,
        budget,
        2052,
        2043 + 16 * width,
        budget // 172 * 172,
        budget // (172 + width) * (172 + width),
    ]
    np.testing.assert_array_equal(params, expected)


def validate(r):
    shapes = {
        "logits": (3, 64, 2, 2, 2, 2, 8, 2),
        "live": (3, 64, 2, 2, 2, 2, 2),
        "restored": (3, 512, 2),
        "restoredCheck": (3, 512, 2),
        "params": (7,),
        "control": (3, 2, 120, 4),
        "relative": (3, 1024),
        "loss": (7, 80),
        "gate": (3, 1024, 3),
    }
    if any(r[k].shape != shape for k, shape in shapes.items()):
        raise ValueError("Invalid model outputs")
    errors = (
        "replayError",
        "trainError",
        "liveError",
        "restoreError",
        "restoreCheckError",
    )
    if any(abs(r[k]).max() > 0.003 for k in errors) or not all(
        np.isfinite(v).all() for v in r.values()
    ):
        raise ValueError("Replay discrepancy")
    _budgets(r["params"])
    if abs(r["relative"]).max() > 0.025001 or r["gate"].min() < 0:
        raise ValueError("Invalid bounded write or gate")
    np.testing.assert_allclose(r["gate"].sum(-1), 1, atol=2e-6, rtol=0)
    logits = r["logits"]
    fixed = logits[..., [4, 7], :]
    for profile in (0, 2):
        np.testing.assert_array_equal(fixed[profile], fixed[1])

    def compare(observed, expected):
        np.testing.assert_allclose(observed, expected, atol=0.003, rtol=0)
        np.testing.assert_array_equal(
            sign(paired(observed[..., None, :])), sign(paired(expected[..., None, :]))
        )

    internal = logits[..., 0, :]
    compare(r["live"], internal)
    # The repaired inputs cover exactly the two equal-version diagonals.
    clean = internal.reshape(3, 64, 2, 4, 2, 2)[:, :, :, [0, 3]]
    for name in ("restored", "restoredCheck"):
        compare(r[name].reshape(clean.shape), clean)
    return paired(logits)


def policy(d, raw, frozen_coef=None):
    if len(raw) != 2:
        raise ValueError("Expected two models")
    coef, ridge = controls(d, frozen_coef)
    margins = np.stack([np.concatenate((validate(r), ridge), -1) for r in raw])
    if not np.isfinite(margins).all():
        raise ValueError("Invalid margins")
    vote = sign(margins)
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
        "mix": mix(),
        "rates": RATES,
    }


def report():
    d = io.load(src.DEST, PINS[7918])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7919)]
    return {
        "run": 7921,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7918, 7919, 7920)],
        "methods": METHODS,
        "profiles": src.TRUST.tolist(),
        "layout": "Model, trust profile, tool, temporal order, earlier and recent observed versions, readout. Positive chooses the first answer. Mix gives profile probabilities by true error pair.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
