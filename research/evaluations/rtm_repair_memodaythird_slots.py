"""Rebuild provider predictions and local exception states from discrete receipts."""

import numpy as np
from rtm_repair_memodayflow_bayes import _codes


def _sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)


def _softmax(x):
    exp = np.exp(x - x.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def _weights(pair):
    shapes = {
        "match": (4, 4),
        "observe": (4, 4),
        "decay_0_weight": (16, 5),
        "decay_0_bias": (16,),
        "decay_2_weight": (1, 16),
        "decay_2_bias": (1,),
        "revise_weight_ih": (24, 5),
        "revise_weight_hh": (24, 8),
        "revise_bias_ih": (24,),
        "revise_bias_hh": (24,),
    }
    params = {}
    for name, shape in shapes.items():
        value = np.asarray(pair["internal_memory_" + name])
        if (
            value.shape != shape
            or value.dtype.kind != "f"
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid memory weight {name}")
        params[name] = value.astype(np.float64, copy=False)
    return params


def _update(w, old, current, state, days, archived, reply):
    """Update a batch of active accounts, using the clicked SKU's provider days."""
    prior = _softmax(current)
    same_reply = days == reply[:, None]
    same_history = days == archived[:, None]
    # Total variation from a one-hot receipt is one minus its predicted mass.
    evidence = np.column_stack(
        (
            1 - (prior * same_reply).sum(1),
            reply == archived,
            (old * same_history).sum(1),
            (old * same_reply).sum(1),
            (prior * same_history).sum(1),
        )
    )
    ir, iz, inn = np.split(
        evidence @ w["revise_weight_ih"].T + w["revise_bias_ih"], 3, axis=1
    )
    hr, hz, hn = np.split(
        state @ w["revise_weight_hh"].T + w["revise_bias_hh"], 3, axis=1
    )
    candidate = np.tanh(inn + _sigmoid(ir + hr) * hn)
    revised = candidate + _sigmoid(iz + hz) * (state - candidate)
    x = evidence @ w["decay_0_weight"].T + w["decay_0_bias"]
    decay = (x * _sigmoid(x)) @ w["decay_2_weight"].T + w["decay_2_bias"]
    updated = current * _sigmoid(-decay) + w["observe"][reply[:, None], days]
    return updated, revised


def errors(public, extra, raw, pair, *, methods=3):
    """Return per-branch maximum slot deviations, leaving thresholds to the caller."""
    n = 128 * 64
    w = _weights(pair)
    a = _codes(public, "a", (n, 4, 8), 0, 3)
    h = _codes(public, "h", (n, 8), 0, 3)
    item = _codes(public, "item", (n,), 4, 7)
    probes = _codes(public, "probes", (n, 2), 0, 3)
    receipts = _codes(public, "receipts", (n, 2), 0, 3)
    sku = _codes(public, "sku", (n,), 0, 3)
    selected = np.asarray(public["selected"])
    if methods not in (1, 3) or selected.shape != (3, n):
        raise ValueError("Invalid number of allocations")
    selected = selected[:methods]
    extra = _codes({"extra": extra}, "extra", (methods, n), -1, 3)
    if (
        selected.dtype.kind != "b"
        or not np.array_equal(extra >= 0, selected)
        or (probes[:, 0] == probes[:, 1]).any()
        or (probes == sku[:, None]).any()
    ):
        raise ValueError("Inconsistent extra reads or repeated probes")
    slots = np.asarray(raw["slots"])
    if (
        slots.shape != (methods + 1, 128, 64, 4, 11)
        or slots.dtype.kind != "f"
        or not np.isfinite(slots).all()
    ):
        raise ValueError("Malformed slot capture")
    slots = slots.reshape(methods + 1, n, 4, 11)
    rows = np.arange(n)
    current = w["match"][h[:, None, :], a].sum(axis=2)
    old = _softmax(current)
    state = np.zeros((n, 8))
    for probe, reply in zip(probes.T, receipts.T, strict=True):
        current, state = _update(
            w, old, current, state, a[rows, :, probe], h[rows, probe], reply
        )

    # The same two observations precede every branch. Recompute only rows
    # selected for a third read and never carry them into another branch.
    days = a[rows, :, item]
    target = days[:, :, None] == np.arange(4)
    expected = np.empty((n, 4, 11))
    expected[:, :, 0] = h[rows, item, None] == np.arange(4)
    expected[:, :, 1] = (target * old[:, :, None]).sum(1)
    expected[:, :, 2] = (target * _softmax(current)[:, :, None]).sum(1)
    expected[:, :, 3:] = state[:, None, :]
    result = np.empty(methods + 1)
    result[-1] = np.abs(expected - slots[-1]).max()
    for j, mask in enumerate(selected):
        updated, revised = _update(
            w,
            old[mask],
            current[mask],
            state[mask],
            a[mask, :, sku[mask]],
            h[mask, sku[mask]],
            extra[j, mask],
        )
        branch = expected.copy()
        branch[mask, :, 2] = (target[mask] * _softmax(updated)[:, :, None]).sum(1)
        branch[mask, :, 3:] = revised[:, None, :]
        result[j] = np.abs(branch - slots[j]).max()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite slot reconstruction")
    return result
