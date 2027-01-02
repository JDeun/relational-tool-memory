"""Verify that third receipts affect current reads only, across all three paths."""

import numpy as np
from rtm_repair_memodayalarm_replay import _PATHS, _ROWS, _float
from rtm_repair_memodayflow_gru import verify_gru


def check(slots, previous, states, codes, weights, gate):
    """Check paired GRU histories and twelve gated codes plus internal reset."""
    previous = np.asarray(previous)
    if previous.shape != (128, 64) or previous.dtype.kind != "i":
        raise ValueError("Expected signed delayed day codes for 128 streams")
    slots = _float(slots, (4, 128, 64, 4, 11), "slots")
    states = _float(states, (3, _ROWS, 16), "states")
    codes = _float(codes, (13, _ROWS, 16), "codes")
    gate = _float(gate, (_ROWS,), "gate")
    if (gate < 0).any() or (gate > 1).any() or len(weights) != 3:
        raise ValueError("Expected attenuation in [0, 1] and three reader weights")

    # Only the two-probe baseline is available for updating recurrent history.
    raw = {"slots": slots[3], "states": states.reshape(3, 128, 64, 16)}
    for path, params in zip(_PATHS, weights, strict=True):
        for key, value in params.items():
            if key.startswith("gru."):
                raw[path + "_" + key.replace(".", "_")] = value
    state_error = verify_gru(raw, previous.astype(np.int64, copy=False).ravel()).max()

    # Check saved codes independently of any small numerical GRU replay drift.
    code_error = 0.0
    for path, params in enumerate(weights):
        w = _float(params["encode.0.weight"], (32, 27), "input weights")
        b = _float(params["encode.0.bias"], (32,), "input bias")
        v = _float(params["encode.2.weight"], (4, 32), "output weights")
        c = _float(params["encode.2.bias"], (4,), "output bias")
        history = (1 - gate[:, None]) * (states[path] @ w[:, 11:].T)
        for current in range(4):
            base = (slots[current].reshape(-1, 11) @ w[:, :11].T + b).reshape(
                _ROWS, 4, 32
            )
            arm = path * 4 + current
            for i in (arm, 12) if arm == 0 else (arm,):
                pre = base if i == 12 else base + history[:, None, :]
                hidden = pre * (0.5 + 0.5 * np.tanh(0.5 * pre))
                expected = (hidden.reshape(-1, 32) @ v.T + c).reshape(_ROWS, 16)
                error = np.abs(expected - codes[i]).max()
                if not np.isfinite(error) or error > 0.005:
                    raise AssertionError(f"Encoder drift at code {i} of {error:.6g}")
                code_error = max(code_error, error)
    return np.array([state_error, code_error])
