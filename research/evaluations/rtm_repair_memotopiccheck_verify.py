"""R8097. Audit the eight-call allocation and repairs on paired service requests."""

from math import comb

import numpy as np
from rtm_repair_memotopic_verify import _worlds


def _equal(saved, expected, field):
    if saved.shape != expected.shape or saved.dtype.kind != expected.dtype.kind:
        raise ValueError(f"Unexpected {field} shape or dtype")
    if expected.dtype.kind == "f":
        np.testing.assert_allclose(
            saved, expected, atol=1e-12, rtol=0, equal_nan=False, err_msg=field
        )
    else:
        np.testing.assert_array_equal(saved, expected, err_msg=field)


def _freeze(y, h):
    """No policy outcomes are available when choosing which providers to check."""
    ids = 8 * np.arange(32)[:, None] + np.arange(4, 8)
    read = np.take(y["pred"], [0, 2], axis=2)
    _equal(h["read"], read, "read")
    actions = np.concatenate(
        (read, y["pred"][:, :, 1:2], y["direct"], h["action"]), axis=2
    )[:, ids]
    if (
        actions.shape != (2, 32, 4, 15, 2)
        or actions.dtype.kind not in "iu"
        or not np.isin(actions[..., 0], (0, 1)).all()
        or not np.isin(actions[..., 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Expected fifteen constrained actions per ambiguous request")

    probability = np.ones((2, 32, 4, 2))
    for field, name in enumerate(("laneLogits", "amountLogits")):
        logits = np.take(y[name][:, ids], [0, 2], axis=3).astype(float)
        np.testing.assert_array_equal(
            logits.argmax(-1) + field, actions[:, :, :, :2, field]
        )
        shifted = logits - logits.max(axis=-1, keepdims=True)
        probability *= 1.0 / np.exp(shifted).sum(-1)
    magnitude = np.abs(np.take(h["margin"][:, ids], [1, 2, 0], axis=-1))
    sim = y["sim"][:, 256 + ids].astype(float)
    vote = np.abs(np.sign(sim[:, :, :, 0] - sim[:, :, :, 1]).sum(-1, dtype=float)) / 6
    signals = np.concatenate((probability, magnitude, vote[..., None]), axis=-1)
    confidence = signals.min(2)
    if not np.isfinite(confidence).all():
        raise ValueError("Nonfinite confidence")
    order = np.random.default_rng(809501).permutation(32).tolist()
    selected = np.zeros((2, 32, 7), bool)
    for model, signal in np.ndindex(2, 6):
        # Stable sort leaves earlier positions in the common permutation first.
        ranked = sorted(order, key=confidence[model, :, signal].__getitem__)
        selected[model, ranked[:8], signal] = True
    selected[:, order[:8], 6] = True
    return actions, confidence, selected


def _tail(failures, repaired):
    # Fix the selection and count placements of the failure labels instead.
    return sum(
        comb(8, j) * comb(24, failures - j)
        for j in range(repaired, min(8, failures) + 1)
    ) / comb(32, failures)


def _grade(d, actions, selected):
    allowed, target, _ = _worlds(d)
    rows = 256 + 8 * np.arange(32)[:, None] + np.arange(4, 8)
    expected = target[rows]
    lane = d["keys"][rows[:, 0], 3].astype(int)
    receipt = allowed[rows[:, 0], lane, 6].astype(int)
    # A single check fixes the two displays of the first question. The
    # second service has the opposite relation and retains the same lane.
    corrected = np.empty_like(expected)
    corrected[..., 0] = lane[:, None]
    corrected[:, ::2, 1] = 6 + receipt[:, None]
    corrected[:, 1::2, 1] = 7 - receipt[:, None]
    np.testing.assert_array_equal(expected, corrected)
    issued = np.where(selected, receipt[None, :, None], -1)
    right = (actions == expected[:, :, None, :]).all(-1)
    base = right.all(2)
    # After correcting the first question, only the other two displays can fail.
    partial = np.where(
        selected[..., None],
        right[:, :, 1::2].all(2)[:, :, None, :],
        base[:, :, None, :],
    )
    full = selected[..., None] | base[:, :, None, :]
    failures = (~base).sum(1)
    expectation = 32 - failures * 24 / 32
    success = full[..., 0].sum(1)
    p = np.array(
        [
            _tail(int(failures[m, 0]), int((~base[m, :, 0] & selected[m, :, 0]).sum()))
            for m in range(2)
        ]
    )
    passed = (
        (success[:, 0] >= success[:, 1:6].max(1) + 2)
        & (success[:, 0] >= expectation[:, 0] + 2)
        & (p <= 0.025)
    )
    return {
        "receipt": issued,
        "base": base,
        "full": full,
        "partial": partial,
        "expectation": expectation,
        "p": p,
        "pass": passed,
    }


def verify(d, y, h, x, z):
    actions, confidence, selected = _freeze(y, h)
    for field, value in (
        ("action", actions),
        ("confidence", confidence),
        ("selected", selected),
    ):
        _equal(x[field], value, field)
    result = _grade(d, actions, selected)
    for field, value in result.items():
        _equal(z[field], value, field)
    return result


def report(*, save=False):
    import rtm_repair_memotopic_data as source
    import rtm_repair_memotopiccheck_policy as p
    import rtm_repair_memotopicroute_policy as route

    d = p.io.load(source.DEST, p.PINS[8086])
    y = p.io.load(source.file(8089, "policy"), p.PINS[8089])
    h = p.io.load(route.DEST, p.PINS[8092])
    x = p.io.load(p.DEST, p.PINS[8095])
    z = p.io.load(p.file(8096, "score"), p.PINS[8096])
    result = verify(d, y, h, x, z)
    meta = {
        "run": 8097,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8086, 8089, 8092, 8095, 8096)],
        "layout": "Recompute six pre-check confidence minima and eight-provider allocations including the permutation control. Reconstruct receipts, complete and partial repairs, uniform expectations and one-sided hypergeometric tails.",
    }
    if save:
        p.io.save(p.file(8097, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
