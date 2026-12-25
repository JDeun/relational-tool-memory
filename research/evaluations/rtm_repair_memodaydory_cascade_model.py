"""Two decisions at layers 42 and 46, with the original pair indices intact."""

import rtm_repair_memodaydory_core as core
import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_cascade_exit import decide
from rtm_repair_memodaydory_cascade_rows import narrow
from rtm_repair_memodaydory_suffix_model import Suffix

MODES = ("learned", "plain", "direct", "reverse", "zero")


class _Decisions:
    def __init__(self, theta, mode):
        self.mode = mode
        self.theta = theta
        self.bits = torch.zeros(8, dtype=torch.bool)
        self.exits = torch.full((8,), -1, dtype=torch.long)
        self.transfer = torch.zeros_like(self.bits)
        self.used = theta.new_zeros(8)
        self.delta = self.gate = None

    def update(self, rows, states, j):
        if (self.exits[rows] != -1).any():
            raise RuntimeError("A retired row cannot reenter a decision")
        if j == 51:
            values = states
        else:
            values = (
                F.normalize(states, dim=-1, eps=1e-12) @ self.theta[:-1]
                + self.theta[-1]
            )
        bits, done, sent, point = decide(
            rows,
            values,
            self.gate,
            adjust=self.mode == "direct" and j != 42,
            final=j == 51,
        )
        finished = rows[done]
        self.bits[finished] = bits[done]
        self.transfer[finished] = sent[done]
        self.exits[finished] = j
        self.used[finished] = point[done]
        return ~done


class Cascade(Suffix):
    """Single-loop dense/compact CPU experiment. No later writes or refits."""

    _plan = None

    def _one_loop(self, select):
        if self._plan is None:
            return super()._one_loop(select)
        state, self._encoded = self._encoded, None
        cond = self.conditions(1)[0]
        combined = state + state
        x = combined
        rows = torch.arange(8)
        for j in range(self.start, 52):
            if j == self.end:
                # The recurrent exit may be on either side of either cut.
                scale = F.softplus(self.w["model.state_update.base_alpha_raw"])
                step = (
                    torch.sigmoid(self.linear("model.state_update.proj", combined))
                    * scale
                )
                proposal = state + step * (x - state)
                x = state + (self.linear("model.loop_seam.exit_gate", cond) + 1.0) * (
                    proposal - state
                )
                del state, combined, step, proposal
            x = self.layer(x, j, cond)
            if j == 42:
                local = self._retain(select)
            elif j == 46:
                pending = self._plan.update(
                    rows, x[core.positions(self._marks)[:2]], 46
                )
                local = pending.nonzero().flatten()
                narrow(self, local)
            else:
                continue
            if not len(local):
                return rows[:0], None
            if len(local) != len(rows):
                x = x.index_select(0, local)
                rows = rows.index_select(0, local)
                if j < self.end:
                    state = state.index_select(0, local)
                    combined = combined.index_select(0, local)
        return rows, self.norm(x) * self.w["model.norm_f.weight"]

    @torch.no_grad()
    def cascade(self, ids, loc, weight, theta, mode):
        """Return bits, exit layers, transfer flags, own readouts, gates, writes.

        Reverse changes only the signed write, preserving the relation used for
        early transfers. An answer learned by transfer keeps the recipient's own
        weak score in the fourth array for inspection.
        """
        if self._plan is not None or self._active or self._recall_request is not None:
            raise RuntimeError("Overlapping cascade requests")
        ref = self.w["model.embed_tokens.weight"]
        h = ref.shape[1]
        if (
            not isinstance(mode, str)
            or mode not in MODES
            or any(
                not isinstance(t, torch.Tensor)
                or t.shape != (size,)
                or t.device.type != "cpu"
                or t.layout != torch.strided
                or t.dtype != ref.dtype
                or not torch.isfinite(t).all()
                for t, size in ((weight, 2 * h + 2), (theta, h + 1))
            )
        ):
            raise ValueError(
                "Expected a matching relation vector, orientation readout and cascade mode"
            )
        plan = _Decisions(theta, mode)

        def select(h42):
            _, plan.delta, _, signed = self._recall_trace
            plan.gate = -signed if mode == "reverse" else signed
            return plan.update(torch.arange(8), h42, 42)

        if mode == "reverse":
            weight = -weight
        elif mode == "zero":
            weight = torch.zeros_like(weight)
        route = "direct" if mode in ("direct", "plain") else "learned"
        self._plan = plan
        try:
            remaining, scores = self.suffix(ids, loc, weight, route, select)
            if len(remaining):
                plan.update(remaining, scores, 51)
            if (plan.exits < 0).any() or not torch.isfinite(plan.delta).all():
                raise ArithmeticError("Incomplete cascade")
            return (
                plan.bits,
                plan.exits,
                plan.transfer,
                plan.used,
                plan.gate,
                plan.delta,
            )
        finally:
            self._plan = None
