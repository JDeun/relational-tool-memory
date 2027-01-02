"""Layer-42 endpoint decisions and optional transfer within a report pair."""

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_suffix_model import Suffix


def _early(h42, theta, relation, transfer):
    orientation = F.normalize(h42, dim=-1, eps=1e-12) @ theta[:-1] + theta[-1]
    if not torch.isfinite(orientation).all():
        raise ArithmeticError("Nonfinite layer-42 orientation")
    immediate = orientation.abs() >= 0.25
    bits = orientation > 0
    transferred = torch.zeros_like(immediate)
    if transfer:
        # Only an independently confident partner can supply a bit. A positive
        # relation predicts disagreement, a negative relation predicts agreement.
        peer = torch.arange(8, device="cpu") ^ 1
        raw = relation.repeat_interleave(2)
        transferred = ~immediate & immediate[peer] & (raw.abs() >= 0.25)
        bits = torch.where(transferred, bits[peer] ^ (raw > 0), bits)
    return bits, immediate, transferred, orientation, relation


class Relay(Suffix):
    """Route only undecided endpoints to the remaining nine Dory layers."""

    @torch.no_grad()
    def relay(self, ids, loc, weight, mode, theta, transfer):
        """Return bits, primary and transfer masks, orientation, raw relation
        and unadjusted suffix margins in ascending order of the remaining rows.

        Base requires no relation weight and transfer=False. Learned and direct
        share the same pre-edit evidence. Only learned edits the hidden state.
        """
        embedding = self.w["model.embed_tokens.weight"]
        if (
            not isinstance(theta, torch.Tensor)
            or theta.device.type != "cpu"
            or theta.layout != torch.strided
            or theta.dtype != embedding.dtype
            or theta.shape != (embedding.shape[1] + 1,)
            or not torch.isfinite(theta).all()
        ):
            raise ValueError(
                "Expected a finite CPU orientation vector matching the backbone"
            )
        if type(transfer) is not bool or (transfer and mode == "base"):
            raise ValueError("Expected a bool transfer flag, False for base")

        decisions = None

        def select(h42):
            nonlocal decisions
            # Recall computed the relation once for all four original pairs.
            decisions = _early(h42, theta, self._recall_trace[2], transfer)
            return ~(decisions[1] | decisions[2])

        keep, margins = self.suffix(ids, loc, weight, mode, select)
        bits, immediate, transferred, orientation, relation = decisions
        bits[keep] = margins > 0
        return bits, immediate, transferred, orientation, relation, margins
