"""Byte-bounded, exact-notice LRU for one frozen inference arm."""

from collections import OrderedDict
from numbers import Integral

import numpy as np


def _copy_row(value, k):
    if isinstance(value, np.ndarray):
        return np.array(value[k], dtype=value.dtype, order="C", copy=True)
    import torch

    return value[k].detach().clone(memory_format=torch.contiguous_format)


def _assemble(rows, key, schema):
    shape, dtype, device = schema
    if device is None:
        if not rows:
            return np.empty((0, *shape), dtype=dtype)
        return np.stack([row[key] for row in rows], dtype=dtype)
    import torch

    if not rows:
        return torch.empty((0, *shape), dtype=dtype, device=device)
    return torch.stack([row[key] for row in rows])


class Cache:
    """Charge eight slot bytes, raw UTF-8 and independently owned tensor rows.

    The budget covers retained entries. Output batches, compilation scratch,
    Python headers and allocator rounding are outside the payload accounting.
    Evictions count removals for capacity, not invalidated notice revisions.
    """

    def __init__(self, limit):
        if not isinstance(limit, Integral) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("Expected a positive integer byte limit")
        self.limit = int(limit)
        self.misses = self.hits = self.evictions = self.used = self.peak = 0
        self._entries = OrderedDict()
        self._schema = {}

    def _validate(self, batch, n):
        if not isinstance(batch, dict) or not batch:
            raise ValueError("Expected a nonempty dictionary of tensors")
        schema = {}
        size = 0
        for key, v in batch.items():
            if not getattr(v, "ndim", 0) or len(v) != n:
                raise ValueError("Expected one dense row per missed notice")
            if isinstance(v, np.ndarray):
                if v.dtype.kind not in "iufc":
                    raise ValueError("Expected numeric arrays")
                schema[key] = (v.shape[1:], v.dtype, None)
                size += v.nbytes // n
            else:
                import torch

                if (
                    not isinstance(v, torch.Tensor)
                    or v.layout != torch.strided
                    or v.dtype == torch.bool
                    or v.is_quantized
                ):
                    raise ValueError("Expected dense numeric tensors")
                schema[key] = (v.shape[1:], v.dtype, v.device)
                size += v[0].numel() * v.element_size()
        if self._schema and self._schema != schema:
            raise ValueError("Compiled tensor schema changed")
        return schema, size

    def read(self, slots, texts, compile_fn):
        """Touch hits in order, compile all misses once, then install in order."""
        if hasattr(slots, "tolist"):
            slots = slots.tolist()
        if isinstance(slots, Integral) or isinstance(texts, str):
            raise TypeError("Expected a slot vector and a sequence of notices")
        slots = list(slots)
        if (
            len(slots) != len(texts)
            or any(
                not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < 256
                for i in slots
            )
            or len(set(slots)) != len(slots)
            or not all(isinstance(t, str) for t in texts)
        ):
            raise ValueError("Expected distinct slots in [0, 255] and aligned strings")
        rows = [None] * len(slots)
        missing = []
        for j, (slot, text) in enumerate(zip(slots, texts, strict=True)):
            slot = int(slot)
            token = text.encode("utf-8")
            entry = self._entries.get(slot)
            if entry is not None and entry[0] == token:
                self.hits += 1
                self._entries.move_to_end(slot)
                rows[j] = entry[1]
            else:
                if entry is not None:
                    self.used -= self._entries.pop(slot)[2]
                missing.append((j, slot, token))
        if missing:
            self.misses += len(missing)
            batch = compile_fn([texts[j] for j, _, _ in missing])
            schema, tensor_bytes = self._validate(batch, len(missing))
            sizes = [8 + len(token) + tensor_bytes for _, _, token in missing]
            if max(sizes) > self.limit:
                raise ValueError("A single cache entry exceeds the byte limit")
            self._schema = schema
            for k, ((j, slot, token), size) in enumerate(
                zip(missing, sizes, strict=True)
            ):
                while self.used + size > self.limit:
                    self.used -= self._entries.popitem(last=False)[1][2]
                    self.evictions += 1
                # A contiguous view can still pin the entire compiler batch.
                # Clone even scalars so each eviction releases only that row.
                row = {key: _copy_row(value, k) for key, value in batch.items()}
                self._entries[slot] = token, row, size
                self.used += size
                self.peak = max(self.peak, self.used)
                rows[j] = row
        return {key: _assemble(rows, key, info) for key, info in self._schema.items()}
