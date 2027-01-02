"""R5754. Vary the mass of historical source O inside the frozen writer."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_copies_memory as audit
import torch

GRID = (0.0, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1.0)


@torch.no_grad()
def predict(layout, answers):
    """Return unconditional target probabilities by episode, mass scale, target."""
    layout, answers = np.asarray(layout), np.asarray(answers)
    if (
        layout.ndim != 2
        or not len(layout)
        or layout.shape[1] != 2
        or layout.dtype.kind not in "iu"
        or answers.shape != (len(layout), 12)
        or answers.dtype.kind not in "iu"
        or not np.isin(layout[:, 0], (0, 1, 2, 3)).all()
        or not np.isin(layout[:, 1], (0, 1)).all()
        or not np.isin(answers, (0, 1)).all()
    ):
        raise ValueError("Expected valid layouts and twelve binary observations")
    memory = audit.scope_run.make_memory().double().eval().requires_grad_(False)
    result = torch.empty((len(layout), len(GRID), 2), dtype=torch.float64)
    for first in range(0, len(layout), 64):
        batch = slice(first, first + 64)
        ledgers, targets = zip(
            *(
                audit._ledgers(l, a, 3)
                for l, a in zip(layout[batch], answers[batch], strict=True)
            ),
            strict=True,
        )
        queries = memory.key.weight.new_tensor(targets)
        packed = [memory.observation_batch(t["group"]) for t in ledgers]
        rows, desc, bits, mass, groups = zip(*packed, strict=True)
        desc, bits, mass, groups = map(torch.cat, (desc, bits, mass, groups))
        old = torch.tensor([[r.group == "O" for r in ledger] for ledger in rows])
        for j, scale in enumerate(GRID):
            scaled = torch.where(old, mass * scale, mass)
            state = memory.write_state(desc, bits, scaled, groups)
            result[batch, j] = memory.read_state(state, queries).sigmoid()
        for j, arm in ((0, "new"), (-1, "group")):
            reference = memory.read_state(audit._state(memory, ledgers, arm), queries)
            torch.testing.assert_close(
                result[batch, j], reference.sigmoid(), rtol=0, atol=1e-10
            )
    if not torch.isfinite(result).all():
        raise ArithmeticError("Nonfinite memory predictions")
    return result.numpy()
