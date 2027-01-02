"""NumPy replay of the three GRU streams saved by R8447 and R8448."""

import numpy as np

_PATHS = ("internal", "external", "direct")
_STREAMS = 128
_LENGTH = 64


def _array(raw, name, shape):
    value = np.asarray(raw[name])
    if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
        raise ValueError(f"Malformed {name}")
    return value.astype(np.float64, copy=False)


def _inputs(slots, previous):
    """Pair the released day at t with the slots from the preceding order."""
    past = slots[:, :-1]
    days = past[..., :3]
    observed = days[
        np.arange(_STREAMS)[:, None], np.arange(_LENGTH - 1), previous[:, 1:]
    ]
    agreement = np.einsum("btdi,btdj->btij", days, days)
    pairs = agreement[..., [0, 0, 1], [1, 2, 2]]
    present = np.ones((_STREAMS, _LENGTH - 1, 1))
    return np.concatenate((observed, past[:, :, 0, 3:], pairs, present), axis=2)


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _replay(raw, path, inputs):
    prefix = path + "_gru_"
    wi = _array(raw, prefix + "weight_ih_l0", (48, 15))
    wh = _array(raw, prefix + "weight_hh_l0", (48, 16))
    bi = _array(raw, prefix + "bias_ih_l0", (48,))
    bh = _array(raw, prefix + "bias_hh_l0", (48,))
    projected = inputs @ wi.T + bi
    states = np.zeros((_STREAMS, _LENGTH, 16))
    # Feed back only reconstructed states. PyTorch applies the reset gate
    # after the hidden projection, including the hidden candidate bias.
    for t in range(1, _LENGTH):
        prev = states[:, t - 1]
        ir, iz, inn = np.split(projected[:, t - 1], 3, axis=1)
        hr, hz, hn = np.split(prev @ wh.T + bh, 3, axis=1)
        reset = _sigmoid(ir + hr)
        update = _sigmoid(iz + hz)
        candidate = np.tanh(inn + reset * hn)
        states[:, t] = candidate + update * (prev - candidate)
    return states


def verify_gru(raw, previous):
    """Return maximum absolute errors in internal, external and direct order."""
    previous = np.asarray(previous)
    if previous.dtype != np.int64 or previous.shape != (_STREAMS * _LENGTH,):
        raise ValueError("Expected a stream-major int64 feedback vector")
    previous = previous.reshape(_STREAMS, _LENGTH)
    if np.any(previous[:, 0] != -1) or not np.isin(previous[:, 1:], np.arange(4)).all():
        raise ValueError("Feedback must begin at the second order of each stream")
    slots = _array(raw, "slots", (_STREAMS, _LENGTH, 4, 11))
    stored = _array(raw, "states", (3, _STREAMS, _LENGTH, 16))
    if np.any(stored[:, :, 0] != 0):
        raise ValueError("Nonzero initial GRU state")
    inputs = _inputs(slots, previous)
    errors = np.empty(3)
    for k, path in enumerate(_PATHS):
        replayed = _replay(raw, path, inputs)
        errors[k] = np.max(np.abs(replayed - stored[k]))
        if not np.isfinite(errors[k]) or errors[k] > 0.003:
            raise AssertionError(f"{path} GRU state drift of {errors[k]:.6g}")
    return errors
