"""Optional one-loop Dory continuation with row selection after layer 42."""

import rtm_repair_memodaydory_core as core
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_lean_model import LeanMixin
from rtm_repair_memodaydory_recall_model import Recall


class Suffix(LeanMixin, Recall):
    """Keep the paired prefill and run the last nine layers on selected rows."""

    @staticmethod
    def _kept_rows(choice):
        if (
            isinstance(choice, torch.Tensor)
            and choice.device.type == "cpu"
            and choice.layout == torch.strided
        ):
            if choice.dtype == torch.bool and choice.shape == (8,):
                return choice.nonzero().flatten()
            if (
                choice.dtype == torch.long
                and choice.shape == (4,)
                and ((choice >= -1) & (choice <= 1)).all()
            ):
                rows = torch.arange(8, device="cpu").view(4, 2)
                return rows[(choice[:, None] == -1) | (choice[:, None] == rows % 2)]
        raise ValueError(
            "Expected four CPU int64 choices in {-1, 0, 1} or eight CPU bools"
        )

    def _retain(self, select):
        if self._recall_trace is None:
            raise RuntimeError("Missing layer-42 read")
        # Recall saved these eight endpoints before applying the learned edit.
        keep = self._kept_rows(select(self._recall_trace[0].clone()))
        if not torch.equal(self._ids, self._snapshot[0]) or not torch.equal(
            self._marks, self._snapshot[1]
        ):
            raise ValueError("Changed prefill tokens or marks")
        if not len(keep):
            self.n_trimmed = self.n_valid = self.n_unique = 0
            return keep
        if len(keep) == 8:
            return keep

        # Original projection IDs coincide only for a shared prefix of the
        # original pair. A surviving second row now owns its own prefix unless
        # the original first row is still present. Never pair up singletons.
        old = self.expand.index_select(0, keep)
        valid = old != self.n_unique
        owned = valid.clone()
        owned[1:] &= old[1:] != old[:-1]
        self.gather = owned.flatten().nonzero().flatten()
        remap = old.new_full((self.n_unique + 1,), len(self.gather))
        remap[old[owned]] = torch.arange(len(self.gather), device="cpu")
        self.expand = remap[old]
        self._restore = self.expand.flatten().masked_fill(~valid.flatten(), 0)
        self._pad = (~valid.flatten()).nonzero().flatten()
        self._ids = self._ids.index_select(0, keep)
        self._marks = self._marks.index_select(0, keep)
        self._shared = self.prefix = self._snapshot = None
        self.n_trimmed = self._ids.numel()
        self.n_valid = int(valid.sum())
        self.n_unique = len(self.gather)
        return keep

    def _checkpoint(self, label, rows):
        """Optional scalar-only RSS hook, inactive on ordinary suffix reads."""

    def _one_loop(self, select):
        # Dory.finish with one iteration. The cutoff can fall on either side
        # of the recurrent exit, so narrow its two residual inputs as well.
        state, self._encoded = self._encoded, None
        cond = self.conditions(1)[0]
        combined = state + state
        x = combined
        for j in range(self.start, self.end):
            if j == 42:
                self._checkpoint("before42", 8)
            x = self.layer(x, j, cond)
            if j == 42:
                self._checkpoint("after42", 8)
                keep = self._retain(select)
                self._checkpoint("selected", len(keep))
                if not len(keep):
                    return keep, None
                if len(keep) < 8:
                    x = x.index_select(0, keep)
                    state = state.index_select(0, keep)
                    combined = combined.index_select(0, keep)
                    self._checkpoint("gathered", len(keep))
        mix = F.softplus(self.w["model.state_update.base_alpha_raw"])
        step = torch.sigmoid(self.linear("model.state_update.proj", combined)) * mix
        proposal = state + step * (x - state)
        state = state + (self.linear("model.loop_seam.exit_gate", cond) + 1.0) * (
            proposal - state
        )
        del x, combined, step, proposal
        for j in range(self.end, 52):
            if j == 42:
                self._checkpoint("before42", 8)
            state = self.layer(state, j, cond)
            if j == 42:
                self._checkpoint("after42", 8)
                keep = self._retain(select)
                self._checkpoint("selected", len(keep))
                if not len(keep):
                    return keep, None
                if len(keep) < 8:
                    state = state.index_select(0, keep)
                    self._checkpoint("gathered", len(keep))
        return keep, self.norm(state) * self.w["model.norm_f.weight"]

    @torch.no_grad()
    def suffix(self, ids, loc, weight, mode, select):
        """Return original row indices and their unadjusted final margins.

        select(pre_edit_h42) returns four CPU int64 choices, -1 for both
        original rows, 0 for first or 1 for second. Alternatively it returns
        eight CPU bools, True to continue that row. With all False the read
        ends at layer 42 and returns two empty vectors. Direct computes the same
        gate as learned but leaves both states and final margins untouched.
        Reconstruction of any missing answers belongs to the caller.
        """
        if (
            self._recall_request is not None
            or self._recall_trace is not None
            or self._active
            or self._marks is not None
            or self._equal_rows is not None
            or self._held is not None
            or self._agreement is not None
            or self._edit is not None
            or self._routing is not None
            or self._gap_request is not None
            or self._enabled_rows is not None
        ):
            raise RuntimeError("Reentrant suffix read")
        embedding = self.w["model.embed_tokens.weight"]
        if (
            not isinstance(mode, str)
            or mode not in ("base", "learned", "direct")
            or not callable(select)
            or self.LAYER != 42
            or len(self.c["layer_types"]) != 52
            or not 0 <= self.start <= 42
            or not self.start < self.end <= 50
            or embedding.device.type != "cpu"
            or embedding.dtype not in (torch.float32, torch.float64)
            or not isinstance(ids, torch.Tensor)
            or ids.ndim != 2
            or len(ids) != 8
            or not isinstance(loc, torch.Tensor)
        ):
            raise ValueError("Expected eight rows and a 52-layer CPU suffix read")
        if mode == "base":
            if weight is not None:
                raise ValueError("Base mode takes no weight")
        elif (
            not isinstance(weight, torch.Tensor)
            or weight.device.type != "cpu"
            or weight.layout != torch.strided
            or weight.dtype != embedding.dtype
            or weight.shape != (2 * embedding.shape[1] + 2,)
            or not torch.isfinite(weight).all()
        ):
            raise ValueError("Expected a finite relation vector matching the backbone")
        try:
            self._recall_request = mode, weight
            tokens = self.prepare(ids, loc)
            if (
                (loc[:, 1] != loc[:, 2]).any()
                or (tokens < 0).any()
                or (tokens >= len(embedding)).any()
            ):
                raise ValueError("Expected isolated report offsets and valid tokens")
            self._checked(self.encode(tokens))
            self._active = True
            keep, z = self._one_loop(select)
            if z is None:
                return keep, embedding.new_empty(0)
            scores = core.margin(self, z, core.positions(self._marks))
            if not torch.isfinite(scores).all():
                raise ArithmeticError("Nonfinite retained margin")
            self._checkpoint("tail", len(keep))
            return keep, scores
        finally:
            self._recall_request = self._recall_trace = None
            self._clear()
