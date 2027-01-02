"""Fixed-capacity inference cache for one reader and a frozen set of weights."""

import numpy as np
import torch

_CAPACITY = 128


class Cache:
    """Each slot retains exactly one raw notice and its compiled tensors."""

    def __init__(self):
        self._texts = [None] * _CAPACITY
        self._buffers = {}
        self.misses = 0
        self.payload = 0

    def _prepare(self, output, n):
        if not isinstance(output, dict) or not output:
            raise ValueError("Expected a nonempty dictionary of compiled tensors")
        if self._buffers and output.keys() != self._buffers.keys():
            raise ValueError("Compiled tensor keys changed")
        for key, value in output.items():
            if not isinstance(value, torch.Tensor) or not value.ndim or len(value) != n:
                raise ValueError("Expected one compiled row per missed notice")
            if self._buffers:
                buf = self._buffers[key]
                if (
                    value.shape[1:] != buf.shape[1:]
                    or value.dtype != buf.dtype
                    or value.device != buf.device
                ):
                    raise ValueError("Compiled tensor schema changed")
        if not self._buffers:
            self._buffers = {
                k: v.new_empty((_CAPACITY, *v.shape[1:])) for k, v in output.items()
            }
            self.payload = sum(
                t.numel() * t.element_size() for t in self._buffers.values()
            )

    @torch.no_grad()
    def read(self, slots, texts, compile_fn):
        """Compile only misses and gather an independent batch in request order."""
        if isinstance(slots, torch.Tensor):
            slots = slots.detach().cpu().numpy()
        ids = np.asarray(slots)
        if (
            ids.ndim != 1
            or ids.size != len(texts)
            or (ids.size and ids.dtype.kind not in "iu")
        ):
            raise ValueError("Expected aligned integer slots and raw notices")
        rows = ids.tolist()
        if len(set(rows)) != len(rows) or any(i < 0 or i >= _CAPACITY for i in rows):
            raise ValueError("Slots must be distinct and in range")
        if not all(isinstance(t, str) for t in texts):
            raise ValueError("Expected raw strings")
        missed = [
            (i, t) for i, t in zip(rows, texts, strict=True) if self._texts[i] != t
        ]

        if missed:
            self.misses += len(missed)
            # An exception during compilation or a partial buffer write must
            # leave every affected slot invalid, including its previous key.
            for i, _ in missed:
                self._texts[i] = None
            output = compile_fn([t for _, t in missed])
            self._prepare(output, len(missed))

        indices = {}
        for buf in self._buffers.values():
            if buf.device not in indices:
                indices[buf.device] = torch.tensor(
                    rows, dtype=torch.long, device=buf.device
                )
        if missed:
            write = indices
            if len(missed) != len(rows):
                targets = [i for i, _ in missed]
                write = {
                    dev: torch.tensor(targets, dtype=torch.long, device=dev)
                    for dev in indices
                }
            for key, buf in self._buffers.items():
                buf.index_copy_(0, write[buf.device], output[key])
            for i, text in missed:
                self._texts[i] = text

        return {
            key: buf.index_select(0, indices[buf.device])
            for key, buf in self._buffers.items()
        }
