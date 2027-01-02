"""Select the initial RTM write for each pair before the recurrent pass."""

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_equal_model import Equal
from rtm_repair_memodaydory_formula_tokens import _quantity
from rtm_repair_memodaydory_unit_tokens import normalize


def signal(records):
    """Compare only the measurement or only the text around the measurement."""
    if not isinstance(records, (list, tuple)) or len(records) != 4:
        raise ValueError("Expected four question and report triples")
    flags = []
    for row in records:
        if (
            not isinstance(row, (list, tuple))
            or len(row) != 3
            or any(not isinstance(s, str) or not s.strip() for s in row)
        ):
            raise ValueError("Expected a question and two nonempty reports")
        question, a, b = row
        left, right = _quantity(a), _quantity(b)
        if normalize(question) != question:
            flags.append(left.groups() != right.groups())
        else:
            # The split itself represents a shared placeholder, so a literal
            # marker in either report cannot collide with the masked quantity.
            flags.append(
                (a[: left.start()], a[left.end() :])
                != (b[: right.start()], b[right.end() :])
            )
    return torch.tensor(flags, dtype=torch.bool, device="cpu")


class Toggle(Equal):
    """Keep the layer-42 policy unchanged while gating the earlier writer."""

    _enabled_rows = None
    _early = None

    def finish(self, original, loops, state=None, after=None):
        if self._enabled_rows is not None:
            if (
                self._early is not None
                or state is None
                or state is original
                or self._marks is None
            ):
                raise RuntimeError("Expected a single shifted input state")
            pos = core.positions(self._marks)[:2]
            prior = original[pos]
            # The immediate writer has already made a private copy of the input.
            state[pos] = torch.where(self._enabled_rows[:, None], state[pos], prior)
            self._early = state[pos] - prior
            if not torch.isfinite(self._early).all():
                raise ArithmeticError("Nonfinite initial RTM write")
        return super().finish(original, loops, state, after)

    @torch.no_grad()
    def toggle(self, ids, loc, params, shared, enable):
        """Return the immediate path outputs and actual initial endpoint changes."""
        if self._enabled_rows is not None:
            raise RuntimeError("Reentrant initial write selection")
        if (
            not isinstance(enable, torch.Tensor)
            or enable.device.type != "cpu"
            or enable.layout != torch.strided
            or enable.dtype != torch.bool
            or enable.shape != (4,)
        ):
            raise ValueError("Expected four CPU boolean pair flags")
        try:
            self._enabled_rows = enable.repeat_interleave(2)
            result = self.equal(ids, loc, "immediate", params, shared)
            if self._early is None:
                raise RuntimeError("Missing initial RTM write")
            return *result, self._early
        finally:
            self._enabled_rows = self._early = None
