"""R5751. Frozen relation-memory audit for repeated source receipts."""

from dataclasses import replace

import numpy as np
import rtm_carry_online_budget_confirmation_source_scope_run as scope_run
import rtm_carry_online_budget_confirmation_source_scope_tools as scope_tools
import torch

from rtm_model.memory import Observation

COPIES = (1, 3, 5)
ARMS = ("group", "rows", "new", "old", "off", "damaged")


def _ledgers(layout, answers, k):
    history, probes, queries = scope_tools.descriptors(*layout)
    old = tuple(
        Observation(
            f"old-{j}", "O" if 4 <= j <= 6 else f"old-{j}", row, int(answers[j])
        )
        for j, row in enumerate(history)
    )
    new = tuple(
        Observation(
            f"probe-{j}", "ABC"[i], probes[i], int(answers[9 + i]), "intervention"
        )
        for j, i in enumerate((0,) * k + (1, 2))
    )
    group = old + new
    return {
        "group": group,
        "rows": tuple(replace(r, group=r.identity) for r in group),
        "new": old[:4] + old[7:] + new,
        "old": old,
        "damaged": old + (replace(new[0], group="B"),) + new[1:],
    }, queries


def _state(memory, ledgers, arm):
    inputs = (memory.observation_batch(rows[arm])[1:] for rows in ledgers)
    return memory.write_state(*(torch.cat(x) for x in zip(*inputs, strict=True)))


def _repair(memory, ledger, query, clean, index, prediction):
    memory.replace_observations(ledger["damaged"])
    memory.correct(ledger["group"][9])
    restored = scope_run.state(memory)
    errors = [
        (a[index : index + 1].double() - b.double()).abs().max()
        for a, b in zip(clean, restored, strict=True)
    ]
    p = memory.read_state(restored, query).sigmoid()[0]
    errors.append((prediction - p).abs().max())
    return torch.stack(errors).max()


@torch.no_grad()
def evaluate(layout, answers):
    """Predict both targets from the public layout and twelve observed bits only."""
    layout, answers = np.asarray(layout), np.asarray(answers)
    if (
        layout.ndim != 2
        or not len(layout)
        or layout.shape[1] != 2
        or layout.dtype.kind not in "iu"
        or answers.dtype.kind not in "iu"
        or answers.shape != (len(layout), 12)
        or not np.isin(layout[:, 0], (0, 1, 2, 3)).all()
        or not np.isin(layout[:, 1], (0, 1)).all()
        or not np.isin(answers, (0, 1)).all()
    ):
        raise ValueError(
            "Expected valid layouts and twelve binary observations per episode"
        )
    memory = scope_run.make_memory().double().eval().requires_grad_(False)
    n = len(layout)
    pred = torch.empty((n, len(COPIES), len(ARMS), 2), dtype=torch.float64)
    restore = torch.empty(n, dtype=torch.float64)
    for first in range(0, n, 64):
        batch = slice(first, min(first + 64, n))
        for j, k in enumerate(COPIES):
            ledgers, targets = zip(
                *(
                    _ledgers(l, a, k)
                    for l, a in zip(layout[batch], answers[batch], strict=True)
                ),
                strict=True,
            )
            query = memory.key.weight.new_tensor(targets)
            group = _state(memory, ledgers, "group")
            for arm, kind in enumerate(ARMS):
                if kind == "off":
                    state = group._replace(relations=torch.zeros_like(group.relations))
                elif kind == "group":
                    state = group
                else:
                    state = _state(memory, ledgers, kind)
                pred[batch, j, arm] = memory.read_state(state, query).sigmoid()
            if k == 3:
                for i, ledger in enumerate(ledgers):
                    restore[first + i] = _repair(
                        memory,
                        ledger,
                        query[i : i + 1],
                        group,
                        i,
                        pred[first + i, j, 0],
                    )
    shift = (pred[:, 1, ARMS.index("damaged")] - pred[:, 1, 0]).abs().amax(dim=1)
    result = {
        "predictions": pred.numpy(),
        "restoreError": restore.numpy(),
        "corruptedShift": shift.numpy(),
    }
    if any(not np.isfinite(a).all() for a in result.values()):
        raise ArithmeticError("Nonfinite frozen memory result")
    return result
