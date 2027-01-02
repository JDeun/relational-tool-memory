"""One paired Dory pass with a signed confidence weight on the layer-42 edit."""

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_boundwrite_run import features
from rtm_repair_memodaydory_contrast_model import Contrast, correction

SCALAR = ("scalar", "scalarX", "scalarZ")
POLICIES = ("signed", "reverse", "gated", *SCALAR)


def update(state, probe, policy):
    """Scale the already clipped half-difference, with a common signed weight per pair."""
    if policy not in POLICIES:
        raise ValueError("Unknown agreement policy")
    if policy == "gated":
        return correction(state, probe, "gated")
    clipped, diag = correction(state, probe, "always")
    a, b = (probe / 2).tanh().reshape(-1, 2).unbind(1)
    coef = (a * b if policy == "reverse" else -a * b).repeat_interleave(2)
    delta = clipped * coef[:, None]
    diag[:, 1] = coef
    diag[:, 4] = delta.norm(dim=1)
    diag[:, 5] = diag[:, 4] / diag[:, 2].clamp_min(1e-30)
    if not torch.isfinite(diag).all() or (diag[:, 5] > 1.00001).any():
        raise ArithmeticError("Invalid signed update")
    return delta, diag


def _validate_map(w, policy, embedding):
    d = embedding.shape[1]
    if policy == "scalarX":
        shapes = ((2 * d + 1, 1), (1, 1), (1,))
    elif policy == "scalarZ":
        shapes = ((2 * d + 1, 1), (1, 1))
    elif w is None:
        return
    else:
        shapes = ((d + 1, 4), (4, d))
        if isinstance(w, tuple) and len(w) == 3:
            shapes += ((1,),)
    if (
        not isinstance(w, tuple)
        or len(w) != len(shapes)
        or any(
            not isinstance(x, torch.Tensor)
            or x.shape != shape
            or x.device != embedding.device
            or x.dtype != embedding.dtype
            or not torch.isfinite(x).all()
            for x, shape in zip(w, shapes, strict=True)
        )
        or (len(w) == 3 and w[2].item() <= 0)
    ):
        raise ValueError("Invalid agreement path parameters")


class Agree(Contrast):
    LAYER = 42
    _agreement = None

    def layer(self, x, j, cond=None):
        out = super().layer(x, j, cond)
        if self._agreement is None:
            return out
        policy, readout = self._agreement
        if j == self.LAYER:
            if self._audit is not None:
                raise RuntimeError("Duplicate agreement probe")
            loc = core.positions(self._marks)[:2]
            h = out[loc]
            self._audit = update(h, self._probe(h), policy)
            if not readout and policy not in SCALAR:
                out[loc] += self._audit[0]
        if readout and j + 1 == len(self.c["layer_types"]) and j >= self.end:
            self._unedited = out[core.positions(self._marks)[:2]]
        return out

    @torch.no_grad()
    def agree(self, tokens, marks, policy, w=None, readout=False):
        """Return margins, paired edit and [probe, signed weight, cap, raw, used, fraction]."""
        if (
            self._agreement is not None
            or self._edit is not None
            or self._routing is not None
        ):
            raise RuntimeError("Reentrant agreement update")
        try:
            if (
                not isinstance(policy, str)
                or policy not in POLICIES
                or type(readout) is not bool
                or (readout and policy in SCALAR)
                or not self.start <= self.LAYER < len(self.c["layer_types"])
                or not isinstance(tokens, torch.Tensor)
                or not isinstance(marks, torch.Tensor)
            ):
                raise ValueError("Invalid agreement request")
            embedding = self.w["model.embed_tokens.weight"]
            _validate_map(w, policy, embedding)
            ids = self.prepare(tokens, marks)
            if (
                (ids < 0).any()
                or (ids >= len(embedding)).any()
                or (marks[:, 1] == marks[:, 2]).any()
                or not torch.equal(marks[::2, 1:], marks[1::2, 1:].flip(1))
                or (self.prefix <= marks[::2, 1:].amax(1)).any()
            ):
                raise ValueError("Expected paired source choices on identical reports")
            pos = core.positions(marks)
            x = self.encode(ids)
            state = x
            if w is not None and policy not in ("scalarX", "scalarZ"):
                step = core.writer(x, pos, features(x, pos, 12), w[:2])
                state = core.shifted(x, pos, step)
            self._agreement = policy, readout

            def capture(tail):
                self._unedited = tail[pos[:2]]
                return tail

            after = (
                capture if readout and self.end == len(self.c["layer_types"]) else None
            )
            z = self.finish(x, 1, state, after)
            if self._audit is None or (readout and self._unedited is None):
                raise RuntimeError("Missing agreement probe or unedited tail")
            delta, diag = self._audit
            scores = (
                self._probe(self._unedited + delta)
                if readout
                else core.margin(self, z, pos)
            )
            # These two controls use their own direct fit and the unedited probe.
            if policy == "scalarX":
                change = (features(x, pos, 7) @ w[0]).squeeze(-1)
                limit = 0.05 * w[2] * x[pos[:2]].norm(dim=-1)
                scores = scores + change.clamp(-limit, limit)
            elif policy == "scalarZ":
                scores = scores + (core.features(z, pos) @ w[0]).squeeze(-1)
            if not torch.isfinite(scores).all():
                raise ArithmeticError("Nonfinite agreement margin")
            return scores, delta, diag
        finally:
            self._agreement = self._audit = self._unedited = None
            self._clear()
