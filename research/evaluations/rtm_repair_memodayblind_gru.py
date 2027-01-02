"""R8452–57. Replay eight memory interventions using only NumPy and saved weights."""

import numpy as np
from rtm_repair_memodayflow_gru import _array, _inputs, _replay

_PATHS = (
    "full",
    "probeOnly",
    "outcomeOnly",
    "neither",
    "external",
    "direct",
    "reset",
    "wrong",
)
_PARAMETERS = ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0")


def _mask(inputs, path):
    """Remove the derived features that depend on each hidden source."""
    if path not in ("probeOnly", "outcomeOnly", "neither"):
        return inputs
    result = inputs.copy()
    if path in ("outcomeOnly", "neither"):
        # Suppress the updated day at the observed outcome, the eight local
        # state entries and both dot products with the updated distribution.
        result[..., 2:11] = 0
        result[..., 12:14] = 0
    if path in ("probeOnly", "neither"):
        result[..., :3] = 0
        result[..., 14] = 0
    return result


def check(x, previous, states, weights):
    """Check one backbone and seed. Return the maximum error over all eight paths."""
    if len(weights) != 6:
        raise ValueError("Expected six trained state dictionaries")
    previous = np.asarray(previous)
    if (
        previous.shape != (128, 64)
        or previous.dtype.kind != "i"
        or (previous[:, 0] != -1).any()
        or not np.isin(previous[:, 1:], np.arange(4)).all()
    ):
        raise ValueError("Expected delayed day feedback with a sentinel at each start")
    x = _array({"slots": x}, "slots", (128, 64, 4, 11))
    states = _array({"states": states}, "states", (8, 8192, 16)).reshape(8, 128, 64, 16)
    if np.any(states[:, :, 0] != 0):
        raise ValueError("Nonzero state at a stream boundary")
    inputs = _inputs(x, previous)
    maximum = 0.0
    for k, path in enumerate(_PATHS):
        if path == "reset":
            error = np.abs(states[k]).max()
        else:
            parameters = weights[0 if path == "wrong" else k]
            raw = {
                f"{path}_gru_{name}": parameters["gru." + name] for name in _PARAMETERS
            }
            if path == "wrong":
                shifted = previous.copy()
                shifted[:, 1:] = (shifted[:, 1:] + 1) % 4
                steps = _inputs(x, shifted)
            else:
                steps = _mask(inputs, path)
            reconstructed = _replay(raw, path, steps)
            error = np.abs(reconstructed - states[k]).max()
        if not np.isfinite(error) or error > 0.003:
            raise AssertionError(f"{path} GRU drift of {error:.6g}")
        maximum = max(maximum, float(error))
    return maximum
