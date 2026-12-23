"""Independent NumPy replay of three recurrent paths and six learned switches."""

import numpy as np
from rtm_repair_memodayalarm_replay import _PATHS, _ROWS, _float
from rtm_repair_memodayflow_gru import verify_gru


def _sigmoid(x):
    return 0.5 + 0.5 * np.tanh(x / 2)


def _predict(params, features, signal):
    w = _float(params["hidden.0.weight"], (16, 37), "switch input weights")
    b = _float(params["hidden.0.bias"], (16,), "switch input bias")
    v = _float(params["hidden.2.weight"], (1, 16), "switch output weights")
    c = _float(params["hidden.2.bias"], (1,), "switch output bias")
    # Factor out the last scalar to make the optional signal explicit.
    pre = features @ w[:, :36].T + b + signal[:, None] * w[:, 36]
    return _sigmoid((pre * _sigmoid(pre)) @ v[0] + c[0])


def _reconstruct(slots, states, gate, learned):
    raw = slots.reshape(_ROWS, 4, 11)
    local = np.column_stack((raw[:, :, :3].reshape(_ROWS, 12), raw[:, 0, 3:]))
    zero = np.zeros(_ROWS)
    one = np.ones(_ROWS)
    hard = (gate > 1e-12).astype(np.float64)
    columns = []
    for i, state in enumerate(states):
        features = np.column_stack((local, state))
        current = _predict(learned[2 * i], features, gate)
        blind = _predict(learned[2 * i + 1], features, zero)
        columns.extend((current, zero, one, gate, hard))
        if i == 0:
            lag = np.zeros((128, 64))
            lag[:, 1:] = current.reshape(128, 64)[:, :-1]
            columns.append(lag.ravel())
        columns.append(blind)
    return np.stack(columns)


def check(slots, previous, states, codes, weights, gate, learned, strengths):
    """Compare captured memory states, encoded vectors and switch strengths."""
    previous = np.asarray(previous)
    if previous.shape != (128, 64) or previous.dtype.kind != "i":
        raise ValueError("Expected 128 streams of signed day codes")
    slots = _float(slots, (128, 64, 4, 11), "slots")
    states = _float(states, (3, _ROWS, 16), "states")
    codes = _float(codes, (19, _ROWS, 16), "codes")
    gate = _float(gate, (_ROWS,), "gate")
    strengths = _float(strengths, (19, _ROWS), "strengths")
    if len(weights) != 3 or len(learned) != 6:
        raise ValueError("Expected three readers and two learned switches per reader")
    if any((a < 0).any() or (a > 1).any() for a in (gate, strengths)):
        raise ValueError("Expected attenuation strengths in [0,1]")
    raw = {"slots": slots, "states": states.reshape(3, 128, 64, 16)}
    for name, params in zip(_PATHS, weights, strict=True):
        for key, value in params.items():
            if key.startswith("gru."):
                raw[name + "_" + key.replace(".", "_")] = value
    state_error = verify_gru(raw, previous.astype(np.int64, copy=False).ravel()).max()

    # Use the recorded state for both downstream calculations. The recurrent
    # replay above already measures any error accumulated by that state.
    expected = _reconstruct(slots, states, gate, learned)
    strength_drift = np.abs(expected - strengths).max(axis=1)
    strength_error = strength_drift.max()
    if not np.isfinite(strength_error) or strength_error > 0.005:
        raise AssertionError(
            f"Switch strength {strength_drift.argmax()} drift of {strength_error:.6g}"
        )
    code_error = 0.0
    for i, params in enumerate(weights):
        w = _float(params["encode.0.weight"], (32, 27), "encoder input weights")
        b = _float(params["encode.0.bias"], (32,), "encoder input bias")
        v = _float(params["encode.2.weight"], (4, 32), "encoder output weights")
        c = _float(params["encode.2.bias"], (4,), "encoder output bias")
        local = (slots.reshape(-1, 11) @ w[:, :11].T + b).reshape(_ROWS, 4, 32)
        history = states[i] @ w[:, 11:].T
        for arm in (range(7), range(7, 13), range(13, 19))[i]:
            pre = local + ((1 - expected[arm, :, None]) * history)[:, None, :]
            hidden = pre * _sigmoid(pre)
            rebuilt = (hidden.reshape(-1, 32) @ v.T + c).reshape(_ROWS, 16)
            drift = np.abs(rebuilt - codes[arm]).max()
            if not np.isfinite(drift) or drift > 0.005:
                raise AssertionError(f"Encoder drift at code {arm} of {drift:.6g}")
            code_error = max(code_error, drift)
    return np.array([state_error, code_error, strength_error])
