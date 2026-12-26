"""Recompute two-receipt histories and the selected codes of four readers."""

import numpy as np
from rtm_repair_memodayalarm_replay import _PATHS, _ROWS, _float
from rtm_repair_memodayflow_gru import verify_gru


def _candidates(slots, state, gate, params):
    """Encode both sets of slots under one shared, attenuated history."""
    w = _float(params["encode.0.weight"], (32, 27), "input weights")
    b = _float(params["encode.0.bias"], (32,), "input bias")
    v = _float(params["encode.2.weight"], (4, 32), "output weights")
    c = _float(params["encode.2.bias"], (4,), "output bias")
    local = (slots.reshape(-1, 11) @ w[:, :11].T + b).reshape(2, _ROWS, 4, 32)
    history = (1 - gate[:, None]) * (state @ w[:, 11:].T)
    pre = local + history[None, :, None, :]
    hidden = pre * (0.5 + 0.5 * np.tanh(0.5 * pre))
    return (hidden.reshape(-1, 32) @ v.T + c).reshape(2, _ROWS, 16)


def check(slots, previous, states, codes, path_weights, gate, decision):
    """Return maximum GRU state error and maximum code error across all arms."""
    previous = np.asarray(previous)
    decision = np.asarray(decision)
    if previous.shape != (128, 64) or previous.dtype.kind != "i":
        raise ValueError("Expected signed delayed day codes for 128 streams")
    if decision.shape != (4, _ROWS, 4) or decision.dtype.kind != "b":
        raise ValueError("Expected four boolean selection policies per reader")
    slots = _float(slots, (2, 128, 64, 4, 11), "slots")
    states = _float(states, (3, _ROWS, 16), "states")
    codes = _float(codes, (12, _ROWS, 16), "codes")
    gate = _float(gate, (_ROWS,), "gate")
    if (gate < 0).any() or (gate > 1).any() or len(path_weights) != 3:
        raise ValueError("Expected attenuation in [0, 1] and three reader weights")

    # The veto changes the current read only. The delayed outcome at t+1 is
    # always paired with the two-receipt slots at t, even when Learn picked three.
    raw = {"slots": slots[1], "states": states.reshape(3, 128, 64, 16)}
    for path, params in zip(_PATHS, path_weights, strict=True):
        for key, value in params.items():
            if key.startswith("gru."):
                raw[path + "_" + key.replace(".", "_")] = value
    state_error = verify_gru(raw, previous.astype(np.int64, copy=False).ravel()).max()

    # Isolate encoder drift from any small discrepancy in the GRU replay.
    code_error = 0.0
    for path in range(4):
        state = states[path] if path < 3 else np.zeros_like(states[0])
        params = path_weights[path if path < 3 else 0]
        always, two = _candidates(slots, state, gate, params)
        learn = np.where(decision[path, :, 0, None], always, two)
        for arm, expected in enumerate((learn, always, two), start=3 * path):
            drift = np.abs(expected - codes[arm]).max()
            if not np.isfinite(drift) or drift > 0.005:
                raise AssertionError(f"Encoder drift at code {arm} of {drift:.6g}")
            code_error = max(code_error, drift)
    return np.array([state_error, code_error])
