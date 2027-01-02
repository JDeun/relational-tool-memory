"""Label-free NumPy audit of a frozen slope write and matched late controls."""

import numpy as np
from rtm_repair_memodaydory_bridge_detail import _cycle


def _require(condition, name):
    if not condition:
        raise ValueError(f"Invalid {name}")


def _array(data, shape, dtype, name):
    _require(
        type(data) is np.ndarray
        and data.shape == shape
        and data.dtype == dtype
        and np.isfinite(data).all(),
        name,
    )


def _validate(raw, relation, theta, params):
    _require(isinstance(raw, dict), "capture dictionary")
    states = raw.get("h42")
    _require(type(states) is np.ndarray and states.ndim == 4, "h42")
    width = states.shape[-1]
    _require(width > 0, "hidden width")
    _array(relation, (2 * width + 2,), np.float32, "relation")
    _array(theta, (width + 1,), np.float32, "theta")
    _require(isinstance(params, dict), "parameters")
    for name in ("vector", "direct"):
        _array(params.get(name), (width,), np.float32, name)
    _array(params.get("mean"), (), np.float32, "mean")
    _require(
        abs(np.linalg.norm(params["vector"].astype(float)) - 1) <= 2e-7, "vector norm"
    )
    for name in ("bits", "sent", "strong"):
        _array(raw.get(name), (11, 8, 8), np.bool_, name)
    for name in ("h42", "delta"):
        _array(raw.get(name), (11, 8, 8, width), np.float32, name)
    for name in ("amplitude", "tail", "final", "orientation"):
        _array(raw.get(name), (11, 8, 8), np.float32, name)
    for name in ("raw", "gate"):
        _array(raw.get(name), (11, 8, 4), np.float32, name)
    _require(
        np.all(states.view(np.uint32) == states[0].view(np.uint32)), "pre-write states"
    )
    _require(np.all(raw["tail"][[3, 4, 5, 6, 8]] == raw["tail"][0]), "control tails")
    _require(not raw["strong"][2:9].any() and not raw["sent"][2:9].any(), "early exit")
    _require(np.array_equal(raw["bits"][2:9], raw["final"][2:9] > 0), "decisions")
    for name in ("orientation", "raw", "gate", "amplitude"):
        end = 9 if name == "orientation" else 8
        _require(np.all(raw[name][2:end] == raw[name][2]), f"shared {name}")
    for name in ("raw", "gate", "amplitude"):
        _require(not raw[name][8].any(), f"zero {name}")
    _require(not raw["delta"][[3, 4, 5, 6, 8]].any(), "control write")
    _require(np.array_equal(raw["delta"][7], -raw["delta"][2]), "reverse write")
    for arm in (2, 3, 7, 8):
        _require(
            np.array_equal(raw["tail"][arm], raw["final"][arm]), f"late edit {arm}"
        )
    return width


def _error(recorded, calculated, name, atol=2e-5):
    diff = np.abs(recorded.astype(float) - calculated)
    _require(
        np.isfinite(diff).all() and np.all(diff <= atol + 2e-6 * np.abs(calculated)),
        name,
    )
    return float(diff.max())


def verify(raw, relation, theta, params):
    """Audit arms 2..8. The other paths have separate routing and rule checks.

    The saved FP32 head outputs control threshold and sign decisions after an
    independent FP64 check. Restoration covers hidden states and the two
    frozen readouts only. No suffix replay or access to truth is required.
    """
    width = _validate(raw, relation, theta, params)
    h = raw["h42"][2].reshape(64, width)
    delta = raw["delta"][2].reshape(64, width)
    cycle, pre, post, written = _cycle(h, delta, relation, theta)
    score, orientation = raw["raw"][2], raw["orientation"][2].reshape(8, 4, 2)
    errors = {
        "maxRawError": _error(score, pre[0], "relation score"),
        "maxOrientationError": _error(orientation, pre[1], "orientation"),
    }

    gate = np.where(np.abs(score) >= 0.25, np.clip(score, -1, 1), np.float32(0))
    _require(np.array_equal(raw["gate"][2], gate), "gate")
    # Every gated pair participates, irrespective of endpoint confidence.
    sign = np.where(gate > 0, np.float32(-1), np.float32(1))
    first = np.sign(orientation[..., 0] + sign * orientation[..., 1])
    polarity = np.stack((first, sign * first), axis=-1)
    signed = (np.abs(gate[..., None]) * polarity).reshape(64)
    x = h.astype(np.float64)
    norms = np.linalg.norm(x, axis=1)
    radius = np.repeat(norms.reshape(32, 2).min(axis=1), 2)
    amplitude = raw["amplitude"][2].reshape(64)
    expected = 0.05 * radius * signed
    _require(not amplitude[expected == 0].any(), "inactive amplitude")
    errors["maxAmplitudeError"] = _error(amplitude, expected, "amplitude", 1e-12)
    expected_delta = amplitude.astype(float)[:, None] * params["vector"]
    _require(not delta[expected_delta == 0].any(), "inactive write")
    errors["maxDeltaError"] = _error(delta, expected_delta, "write", 1e-12)
    lengths = np.linalg.norm(delta.astype(float), axis=1)
    _require(np.all(lengths <= 0.05 * radius * (1 + 3e-6) + 1e-12), "write budget")
    ratio = np.divide(lengths, radius, out=np.zeros_like(lengths), where=radius > 0)

    unit = x / np.maximum(norms[:, None], 1e-12)
    shifts = {
        4: amplitude * params["mean"],
        5: amplitude * (unit @ params["direct"]),
        6: np.float32(0.4) * signed,
    }
    for arm, shift in shifts.items():
        tail = raw["tail"][arm].reshape(64)
        final = raw["final"][arm].reshape(64)
        # A nonzero gate may vote at zero radius. The average and proxy cannot.
        idle = (signed if arm == 6 else amplitude) == 0
        _require(np.array_equal(tail[idle], final[idle]), f"inactive late edit {arm}")
        errors[f"maxFinalError{arm}"] = _error(final, tail + shift, f"late edit {arm}")
    errors["maxFinalError"] = max(errors[f"maxFinalError{i}"] for i in shifts)

    base = raw["tail"][0].astype(float)
    changes = raw["final"][2:9].astype(float) - base
    return {
        **errors,
        "verified": True,
        "prewriteIdentical": True,
        "controlTailsIdentical": True,
        "gatedPairs": int((gate != 0).sum()),
        "activeRows": int((amplitude != 0).sum()),
        "writtenRows": int(written.sum()),
        "maxWriteOverPairMinNorm": float(ratio.max()),
        "maxWriteL2": float(lengths.max()),
        "maxAbsPostRelationChange": float(np.abs(post[0] - pre[0]).max()),
        "maxAbsPostOrientationChange": float(np.abs(post[1] - pre[1]).max()),
        "arms": list(range(2, 9)),
        "changedMarginsVsBase": (changes != 0).sum(axis=(1, 2)).tolist(),
        "changedBitsVsBase": ((raw["final"][2:9] > 0) != (base > 0))
        .sum(axis=(1, 2))
        .tolist(),
        "maxAbsMarginChangeVsBase": np.abs(changes).max(axis=(1, 2)).tolist(),
        "restoration": cycle,
    }
