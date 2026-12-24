"""Independent GDP replays with every write disabled inside one time interval."""

import torch
from rtm_repair_memodaydory_model import parallel, recurrent
from rtm_repair_memodaydory_retrocheck import _ATOL, _dimensions, _tensor


def _validate(inputs, windows):
    if not isinstance(inputs, tuple) or len(inputs) != 5:
        raise ValueError("Expected five input tensors")
    b, t, n, f = _dimensions(*inputs)
    if not isinstance(windows, tuple) or not windows:
        raise ValueError("Expected a nonempty tuple of windows")
    for window in windows:
        if (
            not isinstance(window, tuple)
            or len(window) != 2
            or any(type(i) is not int for i in window)
            or not 0 <= window[0] <= window[1] <= t
        ):
            raise ValueError("Expected integer bounds 0 <= left <= right <= T")
    if len(set(windows)) != len(windows):
        raise ValueError("Repeated window")
    return b, t, n, f


def _batch(inputs, windows, backend, shape):
    b, t, n, f = shape
    width = len(windows)
    # Group each example's edits consecutively. All source tensors stay private.
    q, k, v, log_g, beta = (
        x[:, None]
        .expand(b, width, *x.shape[1:])
        .clone(memory_format=torch.contiguous_format)
        for x in inputs
    )
    for column, (left, right) in enumerate(windows):
        beta[:, column, left:right].zero_()
    out = backend(*(x.flatten(0, 1) for x in (q, k, v, log_g, beta)))
    _tensor(out, (b * width, t, n, f), q.dtype, finite=False)
    return out[:, -1].reshape(b, width, n, f)


@torch.no_grad()
def replay(inputs, windows, backend=recurrent, chunk=32):
    """Read the final token after suppressing all updates in each [left, right)."""
    if type(chunk) is not int or chunk < 1 or not callable(backend):
        raise ValueError("Expected a positive chunk size and a callable backend")
    shape = _validate(inputs, windows)
    b, _, n, f = shape
    result = inputs[0].new_empty((b, len(windows), n, f))
    for start in range(0, len(windows), chunk):
        block = windows[start : start + chunk]
        # Copy only the final rows so no previous block's full history is retained.
        result[:, start : start + chunk] = _batch(inputs, block, backend, shape)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite final output")
    return result


@torch.no_grad()
def verify(inputs, windows, predicted):
    """Check the predicted reads against both direct batch replays."""
    b, _, n, f = _validate(inputs, windows)
    dtype = inputs[0].dtype
    _tensor(predicted, (b, len(windows), n, f), dtype)
    errors = {}
    for key, backend in (("recurrent", recurrent), ("parallel", parallel)):
        reference = replay(inputs, windows, backend=backend)
        error = (predicted - reference).abs().max().item()
        if not error <= _ATOL[dtype]:
            raise ValueError(f"{key} maximum absolute error exceeds tolerance")
        errors[key] = error
    return errors
