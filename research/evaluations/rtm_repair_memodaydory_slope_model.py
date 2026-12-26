"""Endpoint derivatives of one frozen Dory pass with full causal context."""

import rtm_repair_memodaydory_core as core
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_bridge_model import Bridge
from rtm_repair_memodaydory_model import Dory, parallel


def _pair(net, condition, sequence, encoded, last):
    """Differentiate only two replacement endpoints. Release this graph on return."""
    rows = torch.arange(2, device="cpu")
    # Retain the original time width and all earlier tokens, with separate
    # copies of any shared prefix. Padding can never supply a suffix key.
    valid = torch.arange(sequence.shape[1], device="cpu")[None, :] <= last[:, None]
    x = sequence.masked_fill(~valid[..., None], 0)
    if encoded is not None:
        state = encoded.masked_fill(~valid[..., None], 0)
        step = torch.sigmoid(net.linear("model.state_update.proj", state + state))
        step = step * F.softplus(net.w["model.state_update.base_alpha_raw"])
        multiplier = 1 + net.linear("model.loop_seam.exit_gate", condition)
    with torch.enable_grad():
        endpoint = x[rows, last].detach().requires_grad_()
        x[rows, last] = endpoint
        for j in range(43, 52):
            if j == net.end:
                # The initial recurrent state equals the original encoding.
                # Apply the seam before the first output block, even at 43.
                proposal = state + step * (x - state)
                x = state + multiplier * (proposal - state)
            x = net.layer(x, j, condition)
        final = net.norm(x) * net.w["model.norm_f.weight"]
        scores = core.margin(net, final, (rows, last))
        # The dense suffix has no cross-row operation. Each summand therefore
        # contributes only its own row of the endpoint derivative.
        (gradient,) = torch.autograd.grad(scores.sum(), endpoint)
    return scores.detach(), gradient.detach()


class Slope(Bridge):
    """Use Bridge's unedited compact prefill, then replay through bare Dory."""

    _slope_capture = None

    def layer(self, x, j, cond=None):
        result = super().layer(x, j, cond)
        capture = self._slope_capture
        if j == 42 and capture is not None:
            if capture or self._encoded is None:
                raise RuntimeError("Expected a single unedited layer-42 capture")
            capture.append(result.detach().clone())
            if self.end > 42:
                capture.append(self._encoded.detach().clone())
        return result

    @torch.inference_mode(False)
    @torch.no_grad()
    def slope(self, ids, loc):
        """Return detached (h42, original, replay, gradient) in original row order.

        Margins are Yes minus No. The derivative is with respect to the state
        immediately after block 42, holding all earlier positions fixed.
        """
        if (
            self._slope_capture is not None
            or self._bridge_request is not None
            or self._recall_request is not None
            or self._active
            or self._marks is not None
        ):
            raise RuntimeError("Overlapping slope request")
        if torch.is_autocast_enabled("cpu"):
            raise ValueError("Disable autocast for endpoint differentiation")
        self._slope_capture = []
        try:
            original, h42, *_ = self.recall(ids, loc, None, "base")
            if len(self._slope_capture) != 1 + int(self.end > 42):
                raise RuntimeError("Missing layer-42 context")
            sequence = self._slope_capture[0]
            encoded = self._slope_capture[1] if self.end > 42 else None
            last = loc[:, 0].clone()
            if not torch.equal(sequence[torch.arange(8, device="cpu"), last], h42):
                raise RuntimeError("Captured endpoints differ from the original read")
            # Detached views share the immutable parameter storage. No backbone
            # tensor acquires a gradient, including when a caller marked it trainable.
            dense = Dory(
                self.c, {k: t.detach() for k, t in self.w.items()}, backend=parallel
            )
            condition = dense.conditions(1)[0]
            replay = torch.empty_like(original)
            gradient = torch.empty_like(h42)
            for i in range(0, 8, 2):
                pair = slice(i, i + 2)
                start = encoded[pair] if encoded is not None else None
                replay[pair], gradient[pair] = _pair(
                    dense, condition, sequence[pair], start, last[pair]
                )
            if not torch.isfinite(replay).all() or not torch.isfinite(gradient).all():
                raise ArithmeticError("Nonfinite margin or endpoint gradient")
            return h42.detach(), original.detach(), replay, gradient
        finally:
            self._slope_capture = None
