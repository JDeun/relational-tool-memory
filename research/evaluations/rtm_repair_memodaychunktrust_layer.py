"""Build the continuous trust caches with bounded temporary FFN storage."""

import torch
from rtm_repair_memodaypolyhistory_layer import Reader as OriginalReader


class Reader(OriginalReader):
    """Only cache construction changes. Use the original full-state read path."""

    _arms = (1, 1, 1, 1, 2, 3, 3, 3)

    def __init__(self, block, raw, heads, index, gemma):
        super().__init__(block, raw, heads, index, gemma)
        # Every four rows belong to a single slot. Each complete slot's four
        # pairs therefore refer exclusively to inputs in the same chunk.
        # Store views of the existing endpoint buffer, never a second GPU copy.
        endpoints = self.endpoints.view(2, 256)
        self._chunks = {}
        for size in (256, 128, 64):
            rows = [slice(i, i + size) for i in range(0, 256, size)]
            self._chunks[size] = tuple((row, endpoints[:, row]) for row in rows)

    def _project(self, values, out, *, correction=False):
        layer = self.mlp.down_proj
        if correction or layer.bias is None:
            torch.mm(values, layer.weight.t(), out=out)
        else:
            torch.addmm(layer.bias, values, layer.weight.t(), out=out)

    def _poly(self, x, indices, down, correction):
        left, right = indices.unbind(0)
        h = self.norm(x)
        gate = self.mlp.act_fn(self.mlp.gate_proj(h))
        delta = gate.index_select(0, left).sub_(gate.index_select(0, right))
        up = self.mlp.up_proj(h)
        del h
        self._project(gate.mul_(up), down)
        del gate
        # Only the two usual endpoint projections include a potential bias.
        difference = up.index_select(0, left).sub_(up.index_select(0, right))
        del up
        delta.mul_(difference)
        del difference
        self._project(delta, correction, correction=True)

    def _block(self, x, out):
        h = self.norm(x)
        gate = self.mlp.act_fn(self.mlp.gate_proj(h))
        gate.mul_(self.mlp.up_proj(h))
        del h
        self._project(gate, out)
        del gate
        torch.add(x, self.post(out), out=out)

    def prepare(self, arm):
        if arm in (0, 4, 5):
            return super().prepare(self._arms[arm])
        if arm in (1, 2, 3):
            size = (256, 128, 64)[arm - 1]
            down = torch.empty_like(self.x)
            correction = torch.empty_like(self.x)
            for row, endpoints in self._chunks[size]:
                # Rebase within this chunk only. No device-to-host reads.
                indices = endpoints - row.start if row.start else endpoints
                self._poly(self.x[row], indices, down[row], correction[row])
                del indices
            return down, correction
        if arm in (6, 7):
            size = 128 if arm == 6 else 64
            z = torch.empty_like(self.x)
            for row, _ in self._chunks[size]:
                self._block(self.x[row], z[row])
            return (z,)
        raise ValueError("Unknown chunked reader arm")

    def read(self, arm, cache, p):
        if not 0 <= arm < len(self._arms):
            raise ValueError("Unknown chunked reader arm")
        return super().read(self._arms[arm], cache, p)
