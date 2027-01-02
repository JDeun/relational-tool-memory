"""CPU depthwise convolution with a single reusable tap buffer."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_lean_model import LeanMixin


def _check(x, ndim):
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type != "cpu"
        or x.layout != torch.strided
        or x.dtype not in (torch.float32, torch.float64)
        or x.ndim != ndim
        or not x.numel()
    ):
        raise ValueError("Expected a nonempty strided CPU FP32 or FP64 tensor")
    # Allow transposes and gaps, including a kernel narrowed along its taps.
    # Each varying axis must step beyond the span of the faster axes.
    span = 1
    for stride, size in sorted(zip(x.stride(), x.shape, strict=True)):
        if size > 1:
            if stride < span:
                raise ValueError("Expected nonoverlapping strides")
            span += stride * (size - 1)


@torch.no_grad()
def convolve(padded, kernel):
    """Correlate [batch, padded time, channels] with [channels, width].

    The caller supplies left padding. Taps are accumulated in increasing
    order in the input dtype. The product is rounded before each addition.
    """
    _check(padded, 3)
    _check(kernel, 2)
    batch, length, channels = padded.shape
    width = kernel.shape[1]
    if kernel.dtype != padded.dtype or kernel.shape[0] != channels or width > length:
        raise ValueError("Incompatible convolution channels, width or dtype")
    time = length - width + 1
    output = padded.new_empty((batch, time, channels))
    torch.mul(padded[:, :time], kernel[:, 0], out=output)
    if width > 1:
        product = torch.empty_like(output)
        for tap in range(1, width):
            torch.mul(padded[:, tap : tap + time], kernel[:, tap], out=product)
            output.add_(product)
    return output


class TapMixin(LeanMixin):
    """Use LeanMixin's inference route with bounded convolution scratch."""

    def _lean_convolution(self, x, path, sizes):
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
        # Keep the same gather, projection order and zero padding as LeanMixin.
        b, t, _ = x.shape
        padded = x.new_empty((b, t + width - 1, sum(sizes)))
        padded[:, : width - 1].zero_()
        selected = x.flatten(0, 1).index_select(0, self.gather)
        start = 0
        for tag, size in zip("vkq", sizes, strict=True):
            rows = self.linear(path + tag + "_proj", selected)
            padded[:, width - 1 :, start : start + size].copy_(self._lean_dense(rows))
            start += size
            del rows
        del selected
        convolved = convolve(padded, kernel)
        del padded
        return F.silu(convolved, inplace=True).split(sizes, dim=-1)
