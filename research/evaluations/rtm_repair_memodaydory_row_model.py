"""Limit the depthwise product to two rows while retaining the full tap sum."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_head_conv import _check
from rtm_repair_memodaydory_head_model import Endpoint, Shared
from rtm_repair_memodaydory_lean_model import LeanMixin


@torch.no_grad()
def rows(padded, kernel):
    """Correlate [B,padded time,C] with [C,width] into contiguous [B,time,C]."""
    _check(padded, 3)
    _check(kernel, 2)
    batch, length, channels = padded.shape
    width = kernel.shape[1]
    if kernel.dtype != padded.dtype or kernel.shape[0] != channels or width > length:
        raise ValueError("Incompatible convolution channels, width or dtype")
    output = padded.new_empty((batch, length - width + 1, channels))
    for i in range(0, batch, 2):
        window = padded[i : i + 2].unfold(1, width, 1)
        torch.sum(window * kernel, dim=-1, out=output[i : i + 2])
    return output


def _row_convolution(self, x, path, sizes):
    # Preserve TapMixin's V/K/Q projections, prefix sharing, padding and SiLU.
    weight = self.w[path + "conv1d.weight"]
    if (
        weight.ndim != 3
        or len(sizes) != 3
        or any(type(size) is not int or size <= 0 for size in sizes)
        or weight.shape[:2] != (sum(sizes), 1)
        or not weight.shape[2]
    ):
        raise ValueError("Expected a depthwise V/K/Q convolution kernel")
    kernel = weight[:, 0]
    width = kernel.shape[1]
    b, t, _ = x.shape
    padded = x.new_empty((b, t + width - 1, sum(sizes)))
    padded[:, : width - 1].zero_()
    selected = x.flatten(0, 1).index_select(0, self.gather)
    start = 0
    for tag, size in zip("vkq", sizes, strict=True):
        projection = self.linear(path + tag + "_proj", selected)
        padded[:, width - 1 :, start : start + size].copy_(self._lean_dense(projection))
        start += size
        del projection
    del selected
    convolved = rows(padded, kernel)
    del padded
    return F.silu(convolved, inplace=True).split(sizes, dim=-1)


class OnlyGDP(Shared):
    """Share GDP products with the original full-batch convolution."""

    _lean_convolution = LeanMixin._lean_convolution


class Packed(Shared):
    """Share GDP products with the two-row convolution."""

    _lean_convolution = _row_convolution


class PackedLast(Endpoint):
    """Use the same two-row convolution on the endpoint path."""

    _lean_convolution = _row_convolution
