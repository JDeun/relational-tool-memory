"""R5642–43. Frozen recurrent catalogs and ID replay for unequal segments."""

from numbers import Integral

import torch
from rtm_carry_online_budget_confirmation_source_recurrent import (
    FP,
    advance,
    features,
    read,
    start,
)

LENGTHS = (32, 8, 8)


def grid(lengths=LENGTHS):
    if len(lengths) != 3 or any(
        not isinstance(m, Integral) or isinstance(m, bool) or m <= 0 for m in lengths
    ):
        raise ValueError("Expected three positive segment lengths")
    return torch.cartesian_prod(
        *(torch.arange(m + 1, dtype=torch.long) for m in lengths)
    )


def _check_grid(rows, lengths):
    if rows.dtype != torch.long or not torch.equal(rows, grid(lengths)):
        raise ValueError("Expected the full lexicographic layout grid")


@torch.no_grad()
def catalog(live, params, kind, grid, lengths=LENGTHS):
    """Extend each distinct chronological prefix once, with its true length."""
    _check_grid(grid, lengths)
    state = start(1)
    first = 2 if kind == "reset" else 0
    for j in range(first, 3):
        m = lengths[j]
        count = torch.arange(m + 1).repeat(len(state))
        x = features(torch.full_like(count, m), count, j)
        prev = state.repeat_interleave(m + 1, dim=0)
        state = torch.cat(
            [
                advance(live, params, kind, prev[k : k + 96], x[k : k + 96])[0]
                for k in range(0, len(x), 96)
            ]
        )
    if kind == "reset":
        state = state[grid[:, 2]]
    return state, read(state, params)


def replay(live, p, ledger, *, prefix=None, lengths=LENGTHS):
    """A retracted event leaves the state unchanged and later IDs intact."""
    state = start(len(ledger[0])) if prefix is None else prefix
    states, signals = [], []
    for j in range(0 if prefix is None else 1, 3):
        if j in ledger:
            t = ledger[j]
            x = features(torch.full_like(t, lengths[j]), t, j)
            state, z = advance(live, p, "hidden", state, x)
            signals.append(z)
        states.append(state)
    return states, read(state, p), signals


@torch.no_grad()
def audit(live, p, grid, clean, pred, lengths=LENGTHS):
    _check_grid(grid, lengths)
    ids = torch.linspace(0, len(grid) - 1, 32, dtype=FP).long()
    ledger = {j: x.clone() for j, x in enumerate(grid[ids].T)}
    orig, ref, z = replay(live, p, ledger, lengths=lengths)
    anchor = orig[0]

    def error(a, b):
        value = abs(a - b).max()
        if not torch.isfinite(value):
            raise ArithmeticError("Nonfinite replay error")
        return float(value)

    errors = {
        "cleanState": error(orig[-1], clean[ids]),
        "cleanPrediction": error(ref, pred[ids]),
    }
    original = ledger[1].clone()
    ledger[1] = lengths[1] - original
    raw = {"ids": ids, "clean": ref, "cleanStates": torch.stack(orig)}
    for name in ("corrupt", "retract", "restore"):
        if name == "retract":
            del ledger[1]
        if name == "restore":
            ledger[1] = original
        state, prob, _ = replay(live, p, ledger, prefix=anchor, lengths=lengths)
        full, expected, _ = replay(live, p, ledger, lengths=lengths)
        errors[name + "State"] = error(state[-1], full[-1])
        errors[name + "Prediction"] = error(prob, expected)
        raw[name], raw[name + "States"] = prob, torch.stack(full)
    errors["recoveredState"] = error(raw["restoreStates"], raw["cleanStates"])
    errors["recoveredPrediction"] = error(raw["restore"], ref)
    change = error(raw["corrupt"], ref)
    if not max(errors.values()) < 1e-8 or change <= 1e-10:
        raise ArithmeticError((errors, change))
    return (
        {"errors": errors, "changed": change},
        {k: v.numpy() for k, v in raw.items()},
        z[2][:2],
    )
