"""R8510. Replay posterior mixing at code level and compare native outputs."""

import numpy as np
from rtm_repair_memodayveto_live import _WEIGHTS
from rtm_repair_memodayveto_replay import _PATHS, _ROWS, _candidates, _float, verify_gru
from rtm_repair_memodayveto_rule import _weights, features


def _probability(x, name):
    value = _float(x, (_ROWS,), name)
    if (value < 0).any() or (value > 1).any():
        raise ValueError(f"Invalid {name} probability")
    return value


def _mix(two, always, trust):
    return two + trust[:, None] * (always - two)


def _replay(slots, previous, states, codes, params, gate, trust, fixed):
    # All paths share only the two-receipt slots when carrying history forward.
    states = states.astype(np.float64, copy=False)
    raw = {"slots": slots[1], "states": states.reshape(3, 128, 64, 16)}
    for path, reader in zip(_PATHS, params, strict=True):
        for key, value in reader.items():
            if key.startswith("gru."):
                raw[path + "_" + key.replace(".", "_")] = value
    state_error = verify_gru(raw, previous).max()
    code_error = 0.0
    for path in range(4):
        state = states[path] if path < 3 else np.zeros_like(states[0])
        always, two = _candidates(slots, state, gate, params[path % 3])
        expected = (_mix(two, always, trust), always, two, _mix(two, always, fixed))
        for arm, vector in enumerate(expected, start=4 * path):
            drift = np.abs(codes[arm] - vector).max()
            if not drift <= 0.005:
                raise AssertionError(f"Code {arm} error {drift}")
            code_error = max(code_error, drift)
    return state_error, code_error


def _controls(logits, slots, gate, echo, trust, fitted, selected):
    x3, x2 = slots.reshape(2, _ROWS, 4, 11)
    for path, start in enumerate((0, 8, 16, 25)):
        size = 3 if path == 3 else 8
        always, two = logits[:, start + 1], logits[:, start + 2]
        unselected = logits[~selected, start : start + size]
        reference = np.broadcast_to(two[~selected, None, :], unselected.shape)
        np.testing.assert_allclose(unselected, reference, atol=0.003, rtol=0)
        np.testing.assert_array_equal(unselected.argmax(-1), reference.argmax(-1))
        if path == 3:
            continue
        x = features(two, always, x2, x3, gate)
        w = fitted[path, 0]
        agreement = two.argmax(1) == always.argmax(1)
        accept = ~echo & (agreement | ((x @ w[1:] + w[0]) >= 0))
        expected = (
            np.where(accept[:, None], always, two),
            np.where(echo[:, None], two, always),
            _mix(two, always, trust),
            np.where(trust[:, None] >= 0.5, always, two),
        )
        for offset, ref in zip((3, 4, 5, 7), expected, strict=True):
            arm = start + offset
            got = logits[:, arm]
            np.testing.assert_allclose(
                got, ref, atol=0.003, rtol=0, err_msg=f"Logits {arm}"
            )
            np.testing.assert_array_equal(got.argmax(1), ref.argmax(1))


def checks(public, raw, pred, archive, weights, extra):
    """Verify one backbone, returning eight errors and five change counts per seed."""
    n = _ROWS
    shapes = {
        "slots": (2, 128, 64, 4, 11),
        "states": (3, 3, n, 16),
        "codes": (3, 16, n, 16),
        "logits": (3, n, 28, 4),
        "live": (3, 120, 2, 4),
        "norm": (3, 120, 2),
        "control": (3, 120, 4),
        "prefix": (3, 128, 32, 4),
        "wrong": (3, n, 4),
        "restored": (3, n, 4),
        "restoredCode": (3, n, 16),
    }
    for key, shape in shapes.items():
        x = raw[key]
        if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key} capture")
    if (
        pred.shape != (3, n, 36)
        or pred.dtype.kind not in "iu"
        or not np.isin(pred, np.arange(4)).all()
    ):
        raise ValueError("Expected 36 valid day choices per order and seed")
    selected = np.asarray(public["selected"])
    receipt = np.asarray(extra["extra"])
    if (
        selected.shape != (3, n)
        or selected.dtype.kind != "b"
        or receipt.shape != (1, n)
        or receipt.dtype.kind != "i"
        or (receipt < -1).any()
        or (receipt > 3).any()
        or not np.array_equal(selected[:1], receipt >= 0)
    ):
        raise ValueError("Expected receipts only on the gain allocation")
    selected = selected[0]
    sample = raw["sample"]
    if (
        sample.shape != (120,)
        or sample.dtype.kind not in "iu"
        or (sample < 0).any()
        or (sample >= n).any()
        or np.unique(sample).size != 120
        or not selected[sample].all()
        or (raw["norm"] <= 0).any()
    ):
        raise ValueError("Expected 120 distinct selected rows with nonzero writes")
    archived = public["h"][np.arange(n), public["item"]]
    echo = selected & (receipt[0] == public["h"][np.arange(n), public["sku"]])
    slots = raw["slots"].astype(np.float64, copy=False)
    third, baseline = slots.reshape(2, n, 4, 11)
    np.testing.assert_array_equal(baseline[..., 0].argmax(-1), archived)
    np.testing.assert_array_equal(third[..., :2], baseline[..., :2])
    np.testing.assert_array_equal(third[~selected], baseline[~selected])
    groups = raw["codes"].reshape(3, 4, 4, n, 16)
    for arm in (0, 1, 3):
        np.testing.assert_array_equal(
            groups[:, :, arm, ~selected], groups[:, :, 2, ~selected]
        )
    y = raw["logits"]
    np.testing.assert_array_equal(pred[..., :25], y[:, :, :25].argmax(-1))
    np.testing.assert_array_equal(pred[..., 25], np.broadcast_to(archived, (3, n)))
    np.testing.assert_array_equal(pred[..., 33:], y[:, :, 25:].argmax(-1))
    expected = y[:, sample][:, :, [0, 8]]
    prefix = y[:, :, 0].reshape(3, 128, 64, 4)[:, :, :32]
    gate = _probability(public["gate"], "gate")
    trust = _probability(extra["trust"], "trust").astype(np.float32)
    fixed = _probability(extra["fixed"], "fixed").astype(np.float32)
    weights = _weights(weights, (3, 3))
    out = np.empty((3, 13), dtype=np.float64)
    for j in range(3):
        params = [
            {k: archive[f"s{j}_{arm}_" + k.replace(".", "_")] for k in _WEIGHTS}
            for arm in ("full", "external", "direct")
        ]
        _controls(y[j], slots, gate, echo, trust, weights[j], selected)
        replay = _replay(
            slots,
            public["previous"],
            raw["states"][j],
            raw["codes"][j],
            params,
            gate,
            trust,
            fixed,
        )
        live, half = raw["live"][j], raw["prefix"][j]
        restored, control = raw["restored"][j], raw["control"][j]
        errors = np.r_[
            np.abs(expected[j] - live).max(axis=(0, 2)),
            np.abs(prefix[j] - half).max(),
            np.abs(y[j, :, 0] - restored).max(),
            np.abs(control[:, 0]).max(),
            replay,
            np.abs(raw["restoredCode"][j] - raw["codes"][j, 0]).max(),
        ]
        if (
            not np.isfinite(errors).all()
            or errors[:6].max() > 0.003
            or errors[6] > 0.005
            or errors[7] != 0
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
