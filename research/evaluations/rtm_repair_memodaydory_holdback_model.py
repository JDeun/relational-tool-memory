"""Carry a layer-42 paired write unchanged to the last block or to readout."""

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_agree_model import _validate_map
from rtm_repair_memodaydory_boundwrite_run import features
from rtm_repair_memodaydory_isolate_model import Isolate, _paired_features

LATE = ("late", "latePlain", "lateReverse")
TAIL = ("tailPlain", "tailBound")


class Holdback(Isolate):
    """The original contrast hook computes one gated vector but defers its use."""

    _held = None
    _h42 = None
    _applied = False

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if self._held is None:
            return out
        if j == 42:
            # Advanced indexing copies just the eight unmodified endpoint states.
            self._h42 = out[core.positions(self._marks)[:2]]
        if j == 50 and self._held in LATE:
            if self._audit is None or self._applied:
                raise RuntimeError("Missing or repeated deferred write")
            out[core.positions(self._marks)[:2]] += self._audit[0]
            self._applied = True
        return out

    @torch.no_grad()
    def holdback(self, ids, loc, policy, w=None):
        """Return margins, applied vector, original gate diagnostics and h42."""
        if (
            self._held is not None
            or self._active
            or self._agreement is not None
            or self._edit is not None
            or self._routing is not None
        ):
            raise RuntimeError("Reentrant deferred read")
        try:
            if (
                not isinstance(policy, str)
                or policy not in (*LATE, *TAIL)
                or (policy in ("latePlain", "tailPlain")) != (w is None)
                or self.LAYER != 42
                or len(self.c["layer_types"]) != 52
                or self.end > 50
                or not isinstance(ids, torch.Tensor)
                or ids.ndim != 2
                or len(ids) != 8
                or not isinstance(loc, torch.Tensor)
                or loc.shape != (8, 3)
            ):
                raise ValueError(
                    "Expected a 52-layer isolated path with its own parameters"
                )
            embedding = self.w["model.embed_tokens.weight"]
            _validate_map(
                w, "scalarX" if policy == "tailBound" else "signed", embedding
            )
            tokens = self.prepare(ids, loc)
            if (
                (loc[:, 1] != loc[:, 2]).any()
                or (tokens < 0).any()
                or (tokens >= len(embedding)).any()
            ):
                raise ValueError(
                    "Expected valid tokens and one report endpoint per row"
                )
            pos = core.positions(loc)
            self._held = policy
            # Contrast's direct flag suppresses the edit at 42 and captures
            # the final pre-norm state. A late path uses the normal margin.
            mode = "reverse" if policy == "lateReverse" else "gated"
            self._edit = (42, mode, True)
            x = self.encode(tokens)
            state = x
            if policy in ("late", "lateReverse"):
                step = core.writer(x, pos, features(x, pos, 12), w[:2])
                state = core.shifted(x, pos, step)
            z = self.finish(x, 1, state)
            if (
                self._audit is None
                or self._h42 is None
                or self._unedited is None
                or self._applied != (policy in LATE)
            ):
                raise RuntimeError("Incomplete deferred read")
            delta, diag = self._audit
            if policy in LATE:
                scores = core.margin(self, z, pos)
            else:
                scores = self._probe(self._unedited + delta)
                if policy == "tailBound":
                    change = (_paired_features(x, pos) @ w[0]).squeeze(-1)
                    limit = 0.05 * w[2] * x[pos[:2]].norm(dim=-1)
                    scores = scores + change.clamp(-limit, limit)
            if not torch.isfinite(scores).all():
                raise ArithmeticError("Nonfinite deferred margin")
            return scores, delta, diag, self._h42
        finally:
            self._held = self._h42 = self._edit = self._audit = self._unedited = None
            self._applied = False
            self._clear()
