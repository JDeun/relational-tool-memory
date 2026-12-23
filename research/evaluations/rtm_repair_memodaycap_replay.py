"""Independent NumPy verification of bounded attenuation and matched controls."""

import numpy as np
from rtm_repair_memodayalarm_replay import _PATHS, _ROWS, _float
from rtm_repair_memodayflow_gru import verify_gru
from rtm_repair_memodaytune_replay import _predict, _sigmoid


def _reconstruct(slots, states, gate, learned):
    x = slots.reshape(_ROWS, 4, 11)
    local = np.column_stack((x[:, :, :3].reshape(_ROWS, 12), x[:, 0, 3:]))
    zero, one = np.zeros_like(gate), np.ones_like(gate)
    room = (1 - gate) * np.minimum(1, 3 * gate)
    fixed = gate + room / 3
    columns = []
    for i, weights in enumerate(learned):
        u = _predict(weights, np.column_stack((local, states[i])), gate)
        bounded = gate + room * u
        columns.extend((bounded, zero, one, gate, fixed))
        if i == 0:
            lag = np.zeros((128, 64))
            lag[:, 1:] = bounded.reshape(128, 64)[:, :-1]
            columns.append(lag.ravel())
        columns.append(u)
    return np.stack(columns)


def check(slots, previous, states, codes, weights, gate, learned, strengths):
    """Return largest recurrent-state, encoding and attenuation errors."""
    previous = np.asarray(previous)
    if previous.shape != (128, 64) or previous.dtype.kind != "i":
        raise ValueError("Expected 128 streams of signed day codes")
    slots = _float(slots, (128, 64, 4, 11), "slots")
    states = _float(states, (3, _ROWS, 16), "states")
    codes = _float(codes, (19, _ROWS, 16), "codes")
    gate = _float(gate, (_ROWS,), "gate")
    strengths = _float(strengths, (19, _ROWS), "strengths")
    if len(weights) != 3 or len(learned) != 3:
        raise ValueError("Expected three readers with one gate each")
    if any((x < 0).any() or (x > 1).any() for x in (gate, strengths)):
        raise ValueError("Expected attenuation strengths in [0,1]")
    raw = {"slots": slots, "states": states.reshape(3, 128, 64, 16)}
    for name, params in zip(_PATHS, weights, strict=True):
        for key, value in params.items():
            if key.startswith("gru."):
                raw[name + "_" + key.replace(".", "_")] = value
    state_error = verify_gru(raw, previous.astype(np.int64, copy=False).ravel()).max()

    # The next two checks take the captured states as given, isolating encoder
    # and strength errors from any drift already measured in the GRU.
    expected = _reconstruct(slots, states, gate, learned)
    drift = np.abs(expected - strengths).max(axis=1)
    strength_error = drift.max()
    if not np.isfinite(strength_error) or strength_error > 0.005:
        raise AssertionError(
            f"Switch strength {drift.argmax()} drift of {strength_error:.6g}"
        )
    code_error = 0.0
    for i, params in enumerate(weights):
        w = _float(params["encode.0.weight"], (32, 27), "encoder input weights")
        b = _float(params["encode.0.bias"], (32,), "encoder input bias")
        v = _float(params["encode.2.weight"], (4, 32), "encoder output weights")
        c = _float(params["encode.2.bias"], (4,), "encoder output bias")
        current = (slots.reshape(-1, 11) @ w[:, :11].T + b).reshape(_ROWS, 4, 32)
        history = states[i] @ w[:, 11:].T
        for arm in (range(7), range(7, 13), range(13, 19))[i]:
            pre = current + ((1 - expected[arm, :, None]) * history)[:, None, :]
            hidden = pre * _sigmoid(pre)
            rebuilt = (hidden.reshape(-1, 32) @ v.T + c).reshape(_ROWS, 16)
            error = np.abs(rebuilt - codes[arm]).max()
            if not np.isfinite(error) or error > 0.005:
                raise AssertionError(f"Encoder drift at code {arm} of {error:.6g}")
            code_error = max(code_error, error)
    return np.array([state_error, code_error, strength_error])
