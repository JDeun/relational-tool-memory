"""Symmetric four-bit storage for the three frozen decoder replay tensors."""

from numbers import Integral

import torch

_FIELDS = ("h", "skip", "aux")
_PACKED = frozenset(_FIELDS + tuple(f"{k}_scale" for k in _FIELDS))


@torch.no_grad()
def pack(state):
    """Pack even columns low and odd columns high, with signed two's complement."""
    if state.keys() != set(_FIELDS):
        raise ValueError("Expected h, skip and aux")
    h = state["h"]
    if (
        any(
            not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.dtype != torch.float32
            or x.device != h.device
            or x.shape[0] != h.shape[0]
            or x.shape[1] == 0
            for x in (state[k] for k in _FIELDS)
        )
        or h.shape != state["skip"].shape
    ):
        raise ValueError("Expected aligned float32 matrices on one device")
    out = {}
    for key in _FIELDS:
        x = state[key]
        # The smallest normal FP32 scale also works with flush-to-zero enabled.
        scale = (x.abs().amax(dim=1, keepdim=True) / 7).clamp_min_(
            torch.finfo(torch.float32).tiny
        )
        q = (x / scale).round_().clamp_(-7, 7).to(torch.int8)
        if x.shape[1] % 2:
            q = torch.nn.functional.pad(q, (0, 1))
        low = q[:, ::2] & 15
        high = (q[:, 1::2] & 15) << 4
        out[key] = (low | high).to(torch.uint8)
        out[key + "_scale"] = scale
    return out


@torch.no_grad()
def unpack(packed, width, aux_width):
    """Decode original state widths, using one dummy column for absent aux."""
    if (
        packed.keys() != _PACKED
        or not isinstance(width, Integral)
        or isinstance(width, bool)
        or width < 1
        or not isinstance(aux_width, Integral)
        or isinstance(aux_width, bool)
        or aux_width < 0
    ):
        raise ValueError("Invalid packed fields or widths")
    out = {}
    for key, size in zip(_FIELDS, (width, width, aux_width or 1), strict=True):
        x = packed[key]
        scale = packed[key + "_scale"]
        if (
            not isinstance(x, torch.Tensor)
            or x.dtype != torch.uint8
            or x.ndim != 2
            or x.shape != (packed["h"].shape[0], (size + 1) // 2)
            or x.device != packed["h"].device
            or not isinstance(scale, torch.Tensor)
            or scale.shape != (x.shape[0], 1)
            or scale.dtype != torch.float32
            or scale.device != x.device
        ):
            raise ValueError("Invalid nibble matrix or scale vector")
        code = torch.stack((x & 15, x >> 4), dim=-1).flatten(1)[:, :size]
        # Bias the sign bit to turn unsigned 0..15 into signed -8..7.
        value = (code ^ 8).float().sub_(8)
        out[key] = value * scale
    return out
