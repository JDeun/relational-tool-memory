"""Replay the three trust states and eleven attenuated codes independently."""

import numpy as np
from rtm_repair_memodayflow_gru import verify_gru

_PATHS = ("internal", "external", "direct")
_ROWS = 128 * 64


def _float(x, shape, name):
    x = np.asarray(x)
    if x.dtype.kind != "f" or x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Malformed {name}")
    return x.astype(np.float64, copy=False)


def check(slots, previous, states, codes, weights, gate):
    """Verify the GRUs recursively, then isolate encoder errors using saved states."""
    previous = np.asarray(previous)
    if previous.shape != (128, 64) or previous.dtype.kind != "i":
        raise ValueError("Expected signed delayed day codes for 128 streams")
    slots = _float(slots, (128, 64, 4, 11), "slots")
    states = _float(states, (3, _ROWS, 16), "states")
    codes = _float(codes, (11, _ROWS, 16), "codes")
    gate = _float(gate, (_ROWS,), "gate")
    if (gate < 0).any() or (gate > 1).any() or len(weights) != 3:
        raise ValueError("Expected attenuation in [0, 1] and three reader weights")
    raw = {"slots": slots, "states": states.reshape(3, 128, 64, 16)}
    for path, params in zip(_PATHS, weights, strict=True):
        for key, value in params.items():
            if key.startswith("gru."):
                raw[path + "_" + key.replace(".", "_")] = value
    state_error = verify_gru(raw, previous.astype(np.int64, copy=False).ravel()).max()

    lag = np.zeros((128, 64))
    lag[:, 1:] = gate.reshape(128, 64)[:, :-1]
    shared = (gate, 0.0, 1.0)
    masks = ((*shared, 0.1, lag.ravel()), shared, shared)
    i = 0
    code_error = 0.0
    for j, (params, strengths) in enumerate(zip(weights, masks, strict=True)):
        w = _float(params["encode.0.weight"], (32, 27), "input weights")
        b = _float(params["encode.0.bias"], (32,), "input bias")
        v = _float(params["encode.2.weight"], (4, 32), "output weights")
        c = _float(params["encode.2.bias"], (4,), "output bias")
        # Split the first affine map so attenuation only scales the past.
        current = (slots.reshape(-1, 11) @ w[:, :11].T + b).reshape(_ROWS, 4, 32)
        history = states[j] @ w[:, 11:].T
        for strength in strengths:
            retain = (1 - np.asarray(strength)).reshape(-1, 1)
            pre = current + (retain * history)[:, None, :]
            hidden = pre * (0.5 + 0.5 * np.tanh(0.5 * pre))
            expected = (hidden.reshape(-1, 32) @ v.T + c).reshape(_ROWS, 16)
            drift = np.abs(expected - codes[i]).max()
            if not np.isfinite(drift) or drift > 0.005:
                raise AssertionError(f"Encoder drift at code {i} of {drift:.6g}")
            code_error = max(code_error, drift)
            i += 1
    return np.array([state_error, code_error])
