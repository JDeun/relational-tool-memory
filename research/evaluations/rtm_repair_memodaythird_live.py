"""R8482. Check selective third probes, native interventions and shared histories."""

import numpy as np
from rtm_repair_memodaythird_replay import check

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


def checks(public, raw, pred, archive):
    """Return seven maximum errors and five decision-change counts per seed."""
    n = 128 * 64
    shapes = {
        "slots": (4, 128, 64, 4, 11),
        "states": (3, 3, n, 16),
        "codes": (3, 13, n, 16),
        "logits": (3, n, 14, 4),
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
        pred.shape != (3, n, 23)
        or pred.dtype.kind not in "iu"
        or (pred < 0).any()
        or (pred > 3).any()
    ):
        raise ValueError("Invalid frozen day choices")
    y = raw["logits"]
    np.testing.assert_array_equal(pred[:, :, :14], y.argmax(-1))
    archived = public["h"][np.arange(n), public["item"]]
    slots = raw["slots"].reshape(4, n, 4, 11)
    selected = public["selected"]
    if selected.shape != (3, n) or selected.dtype.kind != "b":
        raise ValueError("Expected a third-probe allocation per method and order")
    baseline = slots[3]
    np.testing.assert_array_equal(baseline[..., 0].argmax(-1), archived)
    # No diagnostic may rewrite the archive or the pre-observation belief.
    for k, mask in enumerate(selected):
        np.testing.assert_array_equal(slots[k, ..., :2], baseline[..., :2])
        np.testing.assert_array_equal(slots[k, ~mask], baseline[~mask])
    np.testing.assert_array_equal(pred[:, :, 14], np.broadcast_to(archived, (3, n)))

    expected = y[:, sample][:, :, [0, 4]]
    prefix = y[:, :, 0].reshape(3, 128, 64, 4)[:, :, :32]
    out = np.empty((3, 12), dtype=np.float64)
    for j in range(3):
        weights = [
            {k: archive[f"s{j}_{arm}_" + k.replace(".", "_")] for k in _WEIGHTS}
            for arm in ("full", "external", "direct")
        ]
        replay = check(
            raw["slots"],
            public["previous"].reshape(128, 64),
            raw["states"][j],
            raw["codes"][j],
            weights,
            public["gate"],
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
            or errors[6] > 0.005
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
