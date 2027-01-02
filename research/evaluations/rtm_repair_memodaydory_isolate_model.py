"""Single-report paired Dory paths with separate causal inputs per source."""

import rtm_repair_memodaydory_core as core
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_agree_model import Agree, _validate_map
from rtm_repair_memodaydory_boundwrite_run import features

DIRECT = ("directX", "directZ", "boundedX")
PROBED = ("plain", "gated", "reverse", "readout", "scalar", "signed")
POLICIES = ("base", "memory", *DIRECT, *PROBED)


def _paired_features(state, pos):
    rows, last, report, _ = pos
    endpoint = state[rows, report]
    # Endpoints can lie at different positions even in the same pair.
    diff = F.normalize(endpoint - endpoint[rows ^ 1], dim=-1)
    unit = F.normalize(state[rows, last], dim=-1)
    return torch.cat((unit, diff, torch.ones_like(unit[:, :1])), 1)


class Isolate(Agree):
    """Each input contains only its own report and its copy of the question."""

    @torch.no_grad()
    def isolate(self, tokens, marks, policy, w=None):
        if (
            self._active
            or self._agreement is not None
            or self._edit is not None
            or self._routing is not None
        ):
            raise RuntimeError("Reentrant isolated read")
        try:
            if (
                not isinstance(policy, str)
                or policy not in POLICIES
                or not isinstance(tokens, torch.Tensor)
                or tokens.ndim != 2
                or len(tokens) != 8
                or not isinstance(marks, torch.Tensor)
                or marks.shape != (8, 3)
                or (policy in ("base", "plain")) != (w is None)
                or (
                    policy in PROBED
                    and not self.start <= self.LAYER < len(self.c["layer_types"])
                )
            ):
                raise ValueError("Invalid isolated path, parameters or batch")
            embedding = self.w["model.embed_tokens.weight"]
            # Both ridge direct maps have the two-tensor scalarZ geometry.
            kind = (
                "scalarX"
                if policy == "boundedX"
                else "scalarZ"
                if policy in DIRECT
                else "signed"
            )
            _validate_map(w, kind, embedding)
            ids = self.prepare(tokens, marks)
            if (
                (marks[:, 1] != marks[:, 2]).any()
                or (ids < 0).any()
                or (ids >= len(embedding)).any()
            ):
                raise ValueError(
                    "Expected one duplicated report endpoint per row and valid token IDs"
                )
            pos = core.positions(marks)
            x = self.encode(ids)
            state = x
            if policy == "memory" or (policy in PROBED and policy != "plain"):
                step = core.writer(x, pos, features(x, pos, 12), w[:2])
                state = core.shifted(x, pos, step)

            # Reuse the original layer hooks. Both scalar and readout suppress
            # the internal edit. Only readout shifts the final pre-norm vector.
            if policy == "signed":
                self._agreement = ("signed", False)
            elif policy in PROBED:
                mode = "reverse" if policy == "reverse" else "gated"
                self._edit = (self.LAYER, mode, policy in ("scalar", "readout"))

            def capture(tail):
                self._unedited = tail[pos[:2]]
                return tail

            after = (
                capture
                if policy == "readout" and self.end == len(self.c["layer_types"])
                else None
            )
            z = self.finish(x, 1, state, after)
            delta = diag = None
            if policy in PROBED:
                if self._audit is None:
                    raise RuntimeError("Missing isolated pair probe")
                delta, diag = self._audit
            if policy == "readout":
                if self._unedited is None:
                    raise RuntimeError("Missing isolated unedited tail")
                scores = self._probe(self._unedited + delta)
            else:
                scores = core.margin(self, z, pos)
            if policy in DIRECT:
                f = _paired_features(z if policy == "directZ" else x, pos)
                change = (f @ w[0]).squeeze(-1)
                if policy == "boundedX":
                    limit = 0.05 * w[2] * x[pos[:2]].norm(dim=-1)
                    change = change.clamp(-limit, limit)
                scores = scores + change
            if not torch.isfinite(scores).all():
                raise ArithmeticError("Nonfinite isolated margin")
            return scores, delta, diag
        finally:
            self._agreement = self._edit = self._audit = self._unedited = None
            self._clear()
