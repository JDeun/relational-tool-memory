"""Single-use CPU prefill for adjacent Dory report pairs.

Only token-wise linear projections are shared. Attention, GDP and convolution
operate on separate causal sequences. The prefix ends before the first differing
token and before either last token, where the two writers may disagree.
"""

import torch
from rtm_repair_memodaydory_model import Dory, parallel


class Compact(Dory):
    """Call prepare(ids, marks) just before each paired read, using the same marks."""

    def __init__(self, cfg, weights, backend=parallel, chunk=2):
        if any(w.device.type != "cpu" for w in weights.values()):
            raise ValueError("CPU weights required")
        super().__init__(cfg, weights, self._chunked)
        self.backend = backend
        self.chunk = self._chunk_size(chunk)
        self.n_full = self.n_trimmed = self.n_valid = self.n_unique = 0
        self._clear()

    @staticmethod
    def _chunk_size(chunk):
        if type(chunk) is not int or chunk < 1:
            raise ValueError("Expected a positive GDP batch size")
        return chunk

    @classmethod
    def load(cls, path, backend=parallel, device="cpu", chunk=2):
        if torch.device(device).type != "cpu":
            raise ValueError("CPU only")
        chunk = cls._chunk_size(chunk)
        net = super().load(path, backend=backend, device="cpu")
        net.chunk = chunk
        return net

    def _chunked(self, q, k, v, log_g, beta):
        if len(q) <= self.chunk:
            return self.backend(q, k, v, log_g, beta)
        inputs = (q, k, v, log_g, beta)
        return torch.cat(
            [
                self.backend(*(x[i : i + self.chunk] for x in inputs))
                for i in range(0, len(q), self.chunk)
            ],
            dim=0,
        )

    def _clear(self):
        self._ids = self._marks = self._snapshot = self._encoded = None
        self.gather = self.expand = self.prefix = None
        self._restore = self._pad = self._shared = None
        self._active = False

    @torch.no_grad()
    def prepare(self, tok, marks):
        """Return the exact tensor to pass to encode. Keep original mark offsets."""
        self._clear()
        if (
            tok.ndim != 2
            or not len(tok)
            or len(tok) % 2
            or marks.shape != (len(tok), 3)
            or tok.device.type != "cpu"
            or marks.device.type != "cpu"
            or tok.dtype != torch.long
            or marks.dtype != torch.long
        ):
            raise ValueError("Expected adjacent CPU int64 token and mark rows")
        last = marks[:, :1]
        if (
            (marks < 0).any()
            or (last >= tok.size(1)).any()
            or (marks[:, 1:] >= last).any()
        ):
            raise ValueError("Invalid record or answer offsets")
        width = int(last.max()) + 1
        positions = torch.arange(tok.size(1), device="cpu")
        valid = positions <= last
        if tok[~valid].any():
            raise ValueError("Expected zero right padding after the answer position")
        valid = valid[:, :width]
        ids = tok[:, :width].contiguous()
        same = ids[::2] == ids[1::2]
        before = positions[:width] < torch.minimum(last[::2], last[1::2])
        shared = same.cumprod(1).bool() & before
        keep = valid.clone()
        keep[1::2] &= ~shared
        self.gather = keep.flatten().nonzero().flatten()
        self.n_full = tok.numel()
        self.n_trimmed = ids.numel()
        self.n_valid = int(valid.sum())
        self.n_unique = self.gather.numel()
        self.prefix = shared.sum(1)
        rows = keep.flatten().cumsum(0).view_as(ids) - 1
        rows[1::2] = torch.where(shared, rows[::2], rows[1::2])
        rows[~valid] = self.n_unique
        self.expand = rows
        # Index a real row for padding, then zero it in place. This avoids
        # concatenating a sentinel row to every projected activations tensor.
        self._restore = rows.flatten().masked_fill(~valid.flatten(), 0)
        self._pad = (~valid.flatten()).nonzero().flatten()
        self._shared = shared
        self._ids, self._marks = ids, marks
        self._snapshot = ids.clone(), marks.clone()
        return ids

    def linear(self, name, x):
        if x.ndim != 3:
            return super().linear(name, x)
        if not self._active or x.shape[:2] != self._ids.shape:
            raise ValueError("Projection outside the prepared prefill")
        selected = x.flatten(0, 1).index_select(0, self.gather)
        y = super().linear(name, selected)
        dense = y.index_select(0, self._restore)
        if self._pad.numel():
            dense.index_fill_(0, self._pad, 0)
        return dense.view(*self._ids.shape, -1)

    @torch.no_grad()
    def encode(self, ids):
        if (
            ids is not self._ids
            or self._snapshot is None
            or self._encoded is not None
            or not torch.equal(ids, self._snapshot[0])
            or not torch.equal(self._marks, self._snapshot[1])
        ):
            self._clear()
            raise ValueError("Use the unmodified output of prepare exactly once")
        self._active = True
        try:
            self._encoded = super().encode(ids)
            return self._encoded
        except Exception:
            self._clear()
            raise
        finally:
            self._active = False

    def _checked(self, state):
        if (
            state.shape != self._encoded.shape
            or state.device.type != "cpu"
            or state.dtype != self._encoded.dtype
            or not torch.equal(state[::2][self._shared], state[1::2][self._shared])
        ):
            raise ValueError("Intervention invalidates the shared prefix")
        return state

    @torch.no_grad()
    def finish(self, original, loops, state=None, after=None):
        try:
            if (
                original is None
                or original is not self._encoded
                or not torch.equal(self._marks, self._snapshot[1])
            ):
                raise ValueError("Expected this call's encoded tokens and marks")
            self._checked(original)
            if state is not None and state is not original:
                self._checked(state)

            def checked_after(x):
                return self._checked(after(x))

            self._active = True
            return super().finish(
                original, loops, state, None if after is None else checked_after
            )
        finally:
            self._clear()
