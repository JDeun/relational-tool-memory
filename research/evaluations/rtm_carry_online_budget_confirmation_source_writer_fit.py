"""R5655–56. Adapt the recurrent writer with a frozen timing readout."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_layout_replay as replay
import rtm_carry_online_budget_confirmation_source_recurrent as core
import torch
from torch.nn import functional as F

FIELDS = ("risk", "timing", "total", "preclip")
STEPS = 96
BATCH = 32
SHAPES = ((2, 8, 8), (16, 8), (8, 8), (8, 4), (4,))


def _order(counts, seed):
    if (
        seed not in (0, 1, 2)
        or counts.shape != (2673,)
        or counts.dtype.kind not in "iu"
        or not ((0 <= counts) & (counts <= STEPS * BATCH)).all()
        or counts.sum() != STEPS * BATCH
    ):
        raise ValueError("Expected a registered seed and 3072 training rows")
    rows = np.repeat(np.arange(len(counts), dtype=np.int64), counts.astype(np.int64))
    np.random.default_rng(np.random.SeedSequence([5655, seed])).shuffle(rows)
    return rows.reshape(STEPS, BATCH)


@torch.enable_grad()
def train(live, kind, seed, params, grid, initial_states, counts, targets, theta):
    """Return a detached parameter bundle, per-step losses and the common order."""
    if (
        kind not in core.TRAIN
        or grid.dtype != torch.long
        or not torch.equal(grid, replay.grid())
        or tuple(tuple(v.shape) for v in params) != SHAPES
        or any(
            v.dtype != core.FP or v.device.type != "cpu" or not v.isfinite().all()
            for v in params
        )
    ):
        raise ValueError("Expected a training arm, the 32/8/8 grid and FP64 parameters")
    order = _order(np.asarray(counts), seed)
    initial_states, targets, theta = (
        np.asarray(v, dtype=np.float64) for v in (initial_states, targets, theta)
    )
    if (
        initial_states.shape != (len(grid), 8)
        or targets.shape != (len(grid),)
        or theta.shape != (9,)
        or not np.isfinite(theta).all()
    ):
        raise ValueError("Invalid starting states, teacher or risk coefficients")
    # Select training rows before any transformation or validity test.
    base, y = initial_states[order], targets[order]
    if not np.isfinite(base).all() or not ((y > 0) & (y < 1)).all():
        raise ValueError(
            "Expected finite training states and interior teacher probabilities"
        )
    goal = torch.from_numpy(np.log(y) - np.log1p(-y))
    timing_w = params[3][:, 1:].detach().clone()
    timing_b = params[4][1:].detach().clone()
    timing_goal = torch.from_numpy(base) @ timing_w + timing_b
    rows = grid[torch.from_numpy(order)]
    x = [
        core.features(torch.full_like(rows[..., j], m), rows[..., j], j)
        for j, m in enumerate(replay.LENGTHS)
    ]

    writer = [torch.nn.Parameter(v.detach().clone()) for v in params[:3]]
    risk_head = torch.nn.Parameter(torch.tensor(theta, dtype=core.FP))
    # The off arm bypasses both writing matrices and the interaction read.
    active = [*(writer[2:] if kind == "off" else writer), risk_head]
    optimizer = torch.optim.Adam(active, lr=0.001)
    history = np.empty((STEPS, len(FIELDS)), dtype=np.float64)
    for step in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        state = core.start(BATCH)
        for block in x:
            state, _ = core.advance(live, writer, kind, state, block[step])
        risk = F.mse_loss(state @ risk_head[:8] + risk_head[8], goal[step])
        timing = F.mse_loss(state @ timing_w + timing_b, timing_goal[step])
        total = risk + 0.1 * timing
        total.backward()
        if any(v.grad is None for v in active):
            raise ArithmeticError("Missing gradient on an active parameter")
        norm = torch.nn.utils.clip_grad_norm_(active, 1, error_if_nonfinite=True)
        history[step] = [float(v.detach()) for v in (risk, timing, total, norm)]
        optimizer.step()
    head = risk_head.detach()
    result = [
        *(v.detach() for v in writer),
        torch.column_stack((head[:8], timing_w)),
        torch.cat((head[8:], timing_b)),
    ]
    if not np.isfinite(history).all() or not all(v.isfinite().all() for v in result):
        raise ArithmeticError("Nonfinite training result")
    return result, history, order
