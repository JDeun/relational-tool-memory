"""Compare matched initial writes while preserving the existing layer-42 policy."""

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_boundwrite_run import features
from rtm_repair_memodaydory_gap_model import paired_gap
from rtm_repair_memodaydory_gappath_model import GapPath
from rtm_repair_memodaydory_mirror_model import reflect


class MirrorPath(GapPath):
    """Apply one original, reflected or component write before recurrence."""

    _mirror_request = None
    _mirror_trace = None

    def finish(self, original, loops, state=None, after=None):
        if self._mirror_request is not None:
            if (
                self._mirror_trace is not None
                or self._marks is None
                or self._enabled_rows is not None
                or self._gap_request is not None
                or state is not original
                or loops != 1
            ):
                raise RuntimeError("Expected one unmodified recurrent input")
            params, enable, source, mode = self._mirror_request
            pos = core.positions(self._marks)
            xend = original[pos[:2]]
            if source == "learned":
                step = core.writer(
                    original, pos, features(original, pos, 12), params[:2]
                )
            else:
                step, _, _ = paired_gap(xend, params, "soft")
            if step.shape != xend.shape or not torch.isfinite(step).all():
                raise ArithmeticError("Invalid initial write")

            active = enable.repeat_interleave(2)[:, None]
            plan = step * active
            yes, no = core.YN
            head = self.w["lm_head.weight"]
            norm = self.w["model.norm_f.weight"]
            if (
                head.ndim != 2
                or head.shape[1] != xend.shape[1]
                or norm.shape != (xend.shape[1],)
                or not 0 <= min(yes, no) <= max(yes, no) < len(head)
            ):
                raise ValueError("Incompatible readout dimensions")
            probe = norm * (head[yes] - head[no])
            reflected, rank = reflect(xend, plan, probe)
            if mode == "original":
                sent = plan
            elif mode == "reflection":
                sent = reflected
            elif mode == "parallel":
                sent = (plan + reflected) / 2
            else:
                sent = (plan - reflected) / 2

            state = original.clone()
            state[pos[:2]] = torch.where(active, xend + sent, xend)
            post = state[pos[:2]]
            early = post - xend
            # Three counterfactual local reads and the actual post-add state.
            local = torch.stack(
                [self._probe(x) for x in (xend, xend + plan, xend + reflected, post)]
            )
            if (
                local.shape != (4, 8)
                or not torch.isfinite(local).all()
                or not torch.isfinite(early).all()
            ):
                raise ArithmeticError("Invalid local mirror trace")
            self._mirror_trace = early, xend, plan, reflected, post, rank, probe, local
        return super().finish(original, loops, state, after)

    @torch.no_grad()
    def mirror_path(self, ids, loc, params, shared, enable, source, mode):
        """Return Equal outputs, actual change, input, plan, reflection, post,
        pair ranks, effective probe and local margins (pre, plan, reflection, post).
        """
        if (
            self._mirror_request is not None
            or self._mirror_trace is not None
            or self._gap_request is not None
            or self._enabled_rows is not None
            or self._marks is not None
        ):
            raise RuntimeError("Reentrant mirror read")
        embedding = self.w["model.embed_tokens.weight"]
        d = embedding.shape[1]
        if (
            not isinstance(source, str)
            or source not in ("learned", "gap")
            or not isinstance(mode, str)
            or mode not in ("original", "reflection", "parallel", "outside")
            or not isinstance(params, tuple)
            or len(params) != 3
            or any(
                not isinstance(t, torch.Tensor)
                or t.device != embedding.device
                or t.layout != torch.strided
                or t.dtype != embedding.dtype
                or not torch.isfinite(t).all()
                for t in params
            )
            or params[0].shape != (d + 1, 4)
            or params[1].shape != (4, d)
            or params[2].shape != (1,)
            or params[2].item() <= 0
            or not isinstance(enable, torch.Tensor)
            or enable.device.type != "cpu"
            or enable.layout != torch.strided
            or enable.dtype != torch.bool
            or enable.shape != (4,)
        ):
            raise ValueError(
                "Expected a mirror source, mode, internal rank-four map and four flags"
            )
        try:
            self._mirror_request = params, enable, source, mode
            result = self.equal(ids, loc, "plain", None, shared)
            if self._mirror_trace is None:
                raise RuntimeError("Missing mirror trace")
            if not all(torch.isfinite(t).all() for t in result):
                raise ArithmeticError("Nonfinite layer-42 read")
            return *result, *self._mirror_trace
        finally:
            self._mirror_request = self._mirror_trace = None
