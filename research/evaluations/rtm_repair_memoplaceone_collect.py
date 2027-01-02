"""Capture the pre-edit query for each row without retaining the model graph."""

import torch


class QueryLog:
    """Collectors for one training epoch, four matched evaluation paths and general text."""

    def __init__(self):
        self._width = None
        self._train = []
        self._paths = {k: [] for k in ("slot0", "external0", "slot1", "external1")}
        self._general = []

    def _snapshot(self, h):
        if (
            not isinstance(h, torch.Tensor)
            or not h.is_floating_point()
            or h.ndim not in (2, 3)
            or not h.numel()
        ):
            raise ValueError("Expected a nonempty batch of floating-point queries")
        if self._width is None:
            self._width = h.shape[-1]
        if h.shape[-1] != self._width:
            raise ValueError("Query width changed")
        # Snapshot just the final token, before the caller can edit its source.
        q = h[:, -1] if h.ndim == 3 else h
        return q.detach().clone(memory_format=torch.contiguous_format)

    def training(self, ix):
        """Return a single-use callback for the given absolute training indices."""
        if (
            not isinstance(ix, torch.Tensor)
            or ix.ndim != 1
            or not ix.numel()
            or ix.dtype != torch.long
        ):
            raise ValueError("Training indices must be a nonempty long vector")
        indices = ix.detach().clone()
        called = False

        def record(h):
            nonlocal called
            if called or len(self._train) >= 64:
                raise ValueError("Unexpected extra training batch")
            q = self._snapshot(h)
            if len(q) != len(indices):
                raise ValueError("Training batch and index lengths differ")
            self._train.append((indices, q))
            called = True

        return record

    def eval_path(self, name):
        """Append evaluation rows in the order they reach the intervention."""
        if name not in self._paths:
            raise ValueError("Unknown evaluation path")
        return lambda h: self._paths[name].append(self._snapshot(h))

    def general(self):
        """Append general rows in call order, independent of sequence length."""
        return lambda h: self._general.append(self._snapshot(h))

    @staticmethod
    def _pack(batches, n, name):
        if sum(map(len, batches)) != n:
            raise ValueError(f"Expected {n} query rows for {name}")
        # Avoid a device synchronization in each training or evaluation hook.
        x = torch.cat(batches).cpu()
        if not torch.isfinite(x.float()).all():
            raise ValueError(f"Non-finite query in {name}")
        return x

    def finish(self):
        """Verify row coverage and exact path agreement, then export float32."""
        if len(self._train) != 64:
            raise ValueError("Expected 64 training batches")
        ix, batches = zip(*self._train, strict=True)
        indices, order = torch.cat(ix).cpu().sort()
        if not torch.equal(indices, torch.arange(1024, device="cpu")):
            raise ValueError("Training indices must cover 0 through 1023 exactly once")
        train = self._pack(batches, 1024, "training")[order]
        test = self._pack(self._paths["slot0"], 1024, "slot0")
        for name in ("external0", "slot1", "external1"):
            other = self._pack(self._paths[name], 1024, name)
            if not torch.equal(test, other):
                raise ValueError(f"Pre-edit queries differ between slot0 and {name}")
        general = self._pack(self._general, 120, "general")
        return {
            "trainQuery": train.float().numpy(),
            "testQuery": test.float().numpy(),
            "generalQuery": general.float().numpy(),
        }
