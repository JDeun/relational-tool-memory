"""R8496. Check third-receipt vetoes, live interventions and shared histories."""

import numpy as np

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


def checks(public, raw, pred, archive, weights, *, rule=None):
    """Return eight maximum errors and five decision-change counts per seed."""
    from rtm_repair_memodayveto_replay import check as replay_codes
    from rtm_repair_memodayveto_rule import check as replay_scores

    n = 128 * 64
    shapes = {
        "slots": (2, 128, 64, 4, 11),
        "states": (3, 3, n, 16),
        "codes": (3, 12, n, 16),
        "logits": (3, n, 22, 4),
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
        pred.shape != (3, n, 28)
        or pred.dtype.kind not in "iu"
        or (pred < 0).any()
        or (pred > 3).any()
    ):
        raise ValueError("Invalid frozen day choices")
    y = raw["logits"]
    np.testing.assert_array_equal(pred[:, :, :19], y[:, :, :19].argmax(-1))
    np.testing.assert_array_equal(pred[:, :, 25:], y[:, :, 19:].argmax(-1))
    archived = public["h"][np.arange(n), public["item"]]
    third, baseline = raw["slots"].reshape(2, n, 4, 11)
    selected = public["selected"]
    if selected.shape != (3, n) or selected.dtype.kind != "b":
        raise ValueError("Expected a third-probe allocation per method and order")
    if not selected[0, sample].all():
        raise AssertionError("Live samples must have received a third diagnostic")
    np.testing.assert_array_equal(baseline[..., 0].argmax(-1), archived)
    # No diagnostic may rewrite the archive or the pre-observation belief.
    np.testing.assert_array_equal(third[..., :2], baseline[..., :2])
    np.testing.assert_array_equal(third[~selected[0]], baseline[~selected[0]])
    np.testing.assert_array_equal(pred[:, :, 19], np.broadcast_to(archived, (3, n)))

    expected = y[:, sample][:, :, [0, 6]]
    prefix = y[:, :, 0].reshape(3, 128, 64, 4)[:, :, :32]
    if raw["decision"].shape != (3, 4, n, 4) or raw["decision"].dtype.kind != "b":
        raise ValueError("Invalid third-receipt decisions")
    if weights.shape != (3, 3, 3, 15) or not np.isfinite(weights).all():
        raise ValueError("Invalid logistic weights")
    verify_rule = replay_scores if rule is None else rule
    score_error = float(verify_rule(raw, weights, public["gate"]))
    if not 0 <= score_error <= 1e-8:
        raise AssertionError("Third-receipt score mismatch")
    out = np.empty((3, 13), dtype=np.float64)
    for j in range(3):
        path_weights = [
            {k: archive[f"s{j}_{arm}_" + k.replace(".", "_")] for k in _WEIGHTS}
            for arm in ("full", "external", "direct")
        ]
        replay = replay_codes(
            raw["slots"],
            public["previous"].reshape(128, 64),
            raw["states"][j],
            raw["codes"][j],
            path_weights,
            public["gate"],
            raw["decision"][j],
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
            score_error,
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
