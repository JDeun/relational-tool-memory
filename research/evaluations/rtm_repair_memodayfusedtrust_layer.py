"""R9449. Recycle independent four-report tiles into two projected features."""

from time import perf_counter_ns

import torch
import triton
import triton.language as tl
from rtm_repair_memodaychunktrust_layer import Reader as ChunkReader


@triton.jit
def _products(
    gate, up, endpoints, products, differences, WIDTH: tl.constexpr, TILE: tl.constexpr
):
    # Each program owns all four rows of one slot for its disjoint columns.
    first = tl.program_id(0) * 4
    row = tl.arange(0, 4)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    off = (first + row[:, None]) * WIDTH + col[None, :]
    left = tl.load(endpoints + first + row).to(tl.int32) - first
    right = tl.load(endpoints + 256 + first + row).to(tl.int32) - first
    a = tl.broadcast_to(left[:, None], (4, TILE))
    b = tl.broadcast_to(right[:, None], (4, TILE))
    g = tl.load(gate + off)
    u = tl.load(up + off)
    dg = tl.gather(g, a, axis=0) - tl.gather(g, b, axis=0)
    du = tl.gather(u, a, axis=0) - tl.gather(u, b, axis=0)
    prod = g * u
    diff = dg * du
    tl.debug_barrier()
    tl.store(products + off, prod)
    tl.store(differences + off, diff)


class Reader(ChunkReader):
    def __init__(self, block, raw, heads, index, gemma):
        super().__init__(block, raw, heads, index, gemma)
        # Preflight the static graph once. Pair metadata shares parent storage.
        endpoints = self.endpoints.view(2, 64, 4)
        if not endpoints.is_contiguous() or not torch.all(
            endpoints // 4 == torch.arange(64, device=endpoints.device)[:, None]
        ):
            raise ValueError("Endpoint crosses the four-report tile")

    def products(self, g, u, inplace):
        width = g.shape[1]
        if (
            g.shape != (256, width)
            or u.shape != g.shape
            or g.device != self.x.device
            or u.device != g.device
            or not g.is_cuda
            or g.dtype != torch.float32
            or u.dtype != g.dtype
            or not g.is_contiguous()
            or not u.is_contiguous()
            or width % 128
            or g.data_ptr() == u.data_ptr()
        ):
            raise ValueError("Expected distinct contiguous full CUDA factors")
        x, y = (g, u) if inplace else (torch.empty_like(g), torch.empty_like(u))
        _products[(64, width // 128)](
            g,
            u,
            self.endpoints,
            x,
            y,
            WIDTH=width,
            TILE=128,
            num_warps=1,
            enable_fp_fusion=False,
        )
        return x, y

    def prepare(self, arm):
        if arm in (0, 1, 4, 5):
            return super().prepare(arm)
        if arm in (2, 3):
            g, u = self._factors()
            x, y = self.products(g, u, arm == 2)
            del g, u
            down = self.mlp.down_proj(x)
            del x
            correction = torch.nn.functional.linear(y, self.mlp.down_proj.weight)
            return down, correction
        if arm in (6, 7):
            size = 256 if arm == 6 else 128
            z = torch.empty_like(self.x)
            for row, _ in self._chunks[size]:
                self._block(self.x[row], z[row])
            return (z,)
        raise ValueError("Unknown cache variant")

    def validate_products(self):
        import numpy as np

        g, u = self._factors()
        a, b = self.endpoints.flatten(1)
        expected = g * u
        correction = (g[a] - g[b]) * (u[a] - u[b])
        errors = np.empty((2, 2))
        first = np.empty(2, np.int64)
        for j, inplace in enumerate((True, False)):
            gate, up = g.clone(), u.clone()
            torch.cuda.synchronize()
            start = perf_counter_ns()
            x, y = self.products(gate, up, inplace)
            torch.cuda.synchronize()
            first[j] = perf_counter_ns() - start
            if (x.data_ptr() == gate.data_ptr()) != inplace or (
                y.data_ptr() == up.data_ptr()
            ) != inplace:
                raise ValueError("Incorrect in-place storage")
            errors[j] = [
                (x - expected).abs().max().item(),
                (y - correction).abs().max().item(),
            ]
        return errors, first
