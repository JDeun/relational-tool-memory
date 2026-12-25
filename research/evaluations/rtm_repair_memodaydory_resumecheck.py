"""Independent GDP state reconstruction and three-token continuation audit."""

from math import isfinite, sqrt
from numbers import Integral

import torch
from rtm_repair_memodaydory_model import parallel
from rtm_repair_memodaydory_retrocheck import _ATOL, _dimensions, _tensor


def _from_zero(q, k, v, log_g, beta):
    """Perform the original writes in order, without a cache or repair formula."""
    b, length, h, d = q.shape
    n, f = v.shape[-2:]
    head = torch.arange(n, device=q.device) // (n // h)

    def normalized(x):
        scaled = x / torch.sqrt(x.square().sum(-1, keepdim=True) + 1e-6)
        return scaled.index_select(-2, head)

    state = q.new_zeros(b, n, d, f)
    keys = normalized(k)
    queries = normalized(q[:, -3:])
    discount = log_g.exp()
    reads = []
    for t in range(length):
        if t == length - 3:
            original = state.clone()
        state.mul_(discount[:, t, :, None, None])
        for j in range(3):
            key = keys[:, t, j]
            old = torch.einsum("bnd,bndf->bnf", key, state)
            error = (v[:, t, j] - old) * beta[:, t, j, :, None]
            state.add_(torch.einsum("bnd,bnf->bndf", key, error))
        if t >= length - 3:
            query = queries[:, t - length]
            reads.append(torch.einsum("bnd,bndf->bnf", query, state) / sqrt(d))
    return original, torch.stack(reads, dim=1)


def _edits(inputs, replacements, positions, start, width):
    b = inputs[0].shape[0]
    block = [
        x[:, None]
        .expand(b, width, *x.shape[1:])
        .clone(memory_format=torch.contiguous_format)
        for x in inputs
    ]
    for offset in range(width):
        case = start + offset
        if not case:
            continue
        index, replace = divmod(case - 1, 2)
        t = int(positions[index])
        if replace:
            block[2][:, offset, t] = replacements[:, t]
        else:
            block[4][:, offset, t].zero_()
    return tuple(x.flatten(0, 1) for x in block)


@torch.no_grad()
def verify(inputs, replacements, positions, states, reads):
    """Verify all pre-continuation states and both independent continuation reads."""
    if not isinstance(inputs, tuple) or len(inputs) != 5:
        raise ValueError("Expected five GDP input tensors")
    b, length, n, f = _dimensions(*inputs)
    q, _, v, _, _ = inputs
    t = length - 3
    if t < 1 or v.size(2) != 3:
        raise ValueError("Expected a prefix and three writes per token")
    if not isinstance(positions, tuple) or any(
        not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= int(i) < t
        for i in positions
    ):
        raise ValueError("Invalid edit positions")
    count = 1 + 2 * len(positions)
    _tensor(replacements, v[:, :t].shape, q.dtype)
    _tensor(states, (b, count, n, q.size(-1), f), q.dtype)
    _tensor(reads, (b, count, 3, n, f), q.dtype)

    errors = {"state": 0.0, "read": 0.0, "parallel": 0.0}

    def compare(key, actual, expected):
        error = (actual - expected).abs().max().item()
        if not isfinite(error) or error > _ATOL[q.dtype]:
            raise ValueError(f"{key} maximum absolute error exceeds tolerance")
        errors[key] = max(errors[key], error)

    # Bound the size of the quadratic matrices used by the triangular solver.
    chunk = min(8, max(1, 2**20 // (b * n * (length * 3) ** 2)))
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        edited = _edits(inputs, replacements, positions, start, stop - start)
        memory, continuation = _from_zero(*edited)
        compare("state", states[:, start:stop].flatten(0, 1), memory)
        observed = reads[:, start:stop].flatten(0, 1)
        compare("read", observed, continuation)
        compare("parallel", observed, parallel(*edited)[:, -3:])
    return errors
