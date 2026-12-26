"""Rebuild recurrent exit projections from the surviving compact Dory rows."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_cut_model import Cut


@torch.no_grad()
def remat_exit(net, x, state, cond):
    """Consume the private residual x at a single-repeat exit, preserving state.

    The prepared compact projection map must already match the surviving rows.
    Only x may be overwritten. The caller owns this contiguous scratch buffer.
    """
    ref = net.w["model.embed_tokens.weight"]
    if (
        net._ids is None
        or net.gather is None
        or not net.gather.numel()
        or torch.is_autocast_enabled("cpu")
        or ref.dtype not in (torch.float32, torch.float64)
        or any(
            not isinstance(t, torch.Tensor)
            or t.layout != torch.strided
            or t.device.type != "cpu"
            or t.dtype != ref.dtype
            for t in (x, state, cond)
        )
        or x.shape != (*net._ids.shape, ref.shape[1])
        or state.shape != x.shape
        or cond.shape != (net.w["model.loop_seam.exit_gate.weight"].shape[1],)
        or not x.is_contiguous()
        or not state.is_contiguous()
        or x.requires_grad
        or any(
            x.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in (state, cond)
        )
    ):
        raise ValueError(
            "Expected prepared compact rows and private CPU residual storage"
        )

    # Compact.linear previously selected from (state + state) at projection
    # time. Gather first so only live, uniquely owned positions are doubled.
    rows = state.flatten(0, 1).index_select(0, net.gather)
    rows.add_(rows)
    projected = net.linear("model.state_update.proj", rows)
    del rows
    step = net._lean_dense(projected)
    del projected
    step.sigmoid_().mul_(F.softplus(net.w["model.state_update.base_alpha_raw"]))
    gain = net.linear("model.loop_seam.exit_gate", cond) + 1.0

    # Preserve the rounding at proposal formation and subtraction, even
    # when the state is large relative to the update.
    x.sub_(state).mul_(step).add_(state)
    del step
    return x.sub_(state).mul_(gain).add_(state)


class Remat(Cut):
    """The same single cut, with no retained doubled input across the loop."""

    def _one_loop(self, select):
        if self._cut_request is None:
            return super()._one_loop(select)
        exit_layer = self._cut_request[1]
        state, self._encoded = self._encoded, None
        cond = self.conditions(1)[0]
        x = state + state
        for j in range(self.start, 52):
            if j == self.end:
                x = remat_exit(self, x, state, cond)
                del state
            x = self.layer(x, j, cond)
            if j == exit_layer:
                keep = self._select_at(x, j, select)
                if not len(keep):
                    return keep, None
                if len(keep) < 8:
                    x = x.index_select(0, keep)
                    if j < self.end:
                        state = state.index_select(0, keep)
        return keep, self.norm(x) * self.w["model.norm_f.weight"]
