"""R8469. Check native interventions, recurrent states and gated reader codes."""

import numpy as np
from rtm_repair_memodaytune_replay import check

_WEIGHTS = (
    "gru.weight_ih_l0",
    "gru.weight_hh_l0",
    "gru.bias_ih_l0",
    "gru.bias_hh_l0",
    "encode.0.weight",
    "encode.0.bias",
    "encode.2.weight",
    "encode.2.bias",
)

_LEARNED = ("hidden.0.weight", "hidden.0.bias", "hidden.2.weight", "hidden.2.bias")


def checks(public, raw, pred, archive):
    """Return eight maximum errors and five decision-change counts per seed."""
    n = 128 * 64
    shapes = {
        "slots": (128, 64, 4, 11),
        "states": (3, 3, n, 16),
        "codes": (3, 19, n, 16),
        "strengths": (3, 19, n),
        "loss": (3, 6, 384),
        "logits": (3, n, 20, 4),
        "live": (3, 120, 2, 4),
        "norm": (3, 120, 2),
        "control": (3, 120, 4),
        "prefix": (3, 128, 32, 4),
        "wrong": (3, n, 4),
        "restored": (3, n, 4),
    }
    for name, shape in shapes.items():
        x = raw[name]
        if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError(f"Invalid {name} capture")
    if (raw["loss"] < 0).any() or not np.all(
        (0 <= raw["strengths"]) & (raw["strengths"] <= 1)
    ):
        raise ValueError("Expected nonnegative losses and attenuation in [0,1]")
    control = raw["control"]
    if (control < 0).any() or (control[..., 2:] % 1 != 0).any():
        raise ValueError("Invalid drift, divergence or general-prompt token ID")
    for name, shape, low, high in (("item", (n,), 4, 7), ("h", (n, 8), 0, 3)):
        x = public[name]
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < low).any()
            or (x > high).any()
        ):
            raise ValueError(f"Invalid item or archived duration in {name}")
    sample = raw["sample"]
    if (
        sample.shape != (120,)
        or sample.dtype.kind not in "iu"
        or (sample < 0).any()
        or (sample >= n).any()
        or len(np.unique(sample)) != 120
        or (raw["norm"] <= 0).any()
    ):
        raise ValueError("Expected 120 distinct sampled rows with nonzero writes")
    if (
        pred.shape != (3, n, 24)
        or pred.dtype.kind not in "iu"
        or (pred < 0).any()
        or (pred > 3).any()
    ):
        raise ValueError("Invalid frozen day choices")
    y = raw["logits"]
    np.testing.assert_array_equal(pred[:, :, :20], y.argmax(-1))
    archived = public["h"][np.arange(n), public["item"]]
    np.testing.assert_array_equal(raw["slots"][..., 0].argmax(-1).ravel(), archived)
    np.testing.assert_array_equal(pred[:, :, 20], np.broadcast_to(archived, (3, n)))

    expected = y[:, sample][:, :, [0, 7]]
    prefix = y[:, :, 0].reshape(3, 128, 64, 4)[:, :, :32]
    out = np.empty((3, 13), dtype=np.float64)
    for j in range(3):
        weights = [
            {k: archive[f"s{j}_{arm}_" + k.replace(".", "_")] for k in _WEIGHTS}
            for arm in ("full", "external", "direct")
        ]
        learned = [
            {k: raw[f"g{j}_{i}_" + k.replace(".", "_")] for k in _LEARNED}
            for i in range(6)
        ]
        replay = check(
            raw["slots"],
            public["previous"].reshape(128, 64),
            raw["states"][j],
            raw["codes"][j],
            weights,
            public["gate"],
            learned,
            raw["strengths"][j],
        )
        live = raw["live"][j]
        half = raw["prefix"][j]
        restored = raw["restored"][j]
        control = raw["control"][j]
        errors = np.r_[
            np.abs(expected[j] - live).max(axis=(0, 2)),
            np.abs(prefix[j] - half).max(),
            np.abs(y[j, :, 0] - restored).max(),
            np.abs(control[:, 0]).max(),
            replay,
        ]
        if (
            not np.isfinite(errors).all()
            or errors[:6].max() > 0.003
            or errors[6:].max() > 0.005
        ):
            raise AssertionError(f"Seed {j} intervention or replay mismatch")
        changes = np.array(
            [
                np.count_nonzero(expected[j].argmax(-1) != live.argmax(-1)),
                np.count_nonzero(prefix[j].argmax(-1) != half.argmax(-1)),
                np.count_nonzero(pred[j, :, 0] != restored.argmax(-1)),
                np.count_nonzero(pred[j, :, 0] != raw["wrong"][j].argmax(-1)),
                np.count_nonzero(control[:, 2] != control[:, 3]),
            ]
        )
        if changes[2]:
            raise AssertionError("A corrected choice differs from the original")
        out[j] = np.r_[errors, changes]
    return out
