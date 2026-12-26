"""R7152. Independently choose the second check and replay follow-up votes."""

import numpy as np
from rtm_repair_orientuse_check import _bank
from rtm_repair_reliant_audit import _read

_H = np.array([(1, 1), (-1, -1), (-1, 1), (1, -1)], dtype=np.int8)
_IDS = np.array([[0, 3], [2, 1]], dtype=np.int8)
_EPS = 1e-12


def _first(q, errors):
    """Posterior over four orientations after the observed first sign."""
    mass = np.column_stack((7 * q, q, 1 - q, 1 - q)) * np.where(errors, 1, 4)
    return mass / mass.sum(axis=1, keepdims=True)


def _edits(mass):
    positive = mass @ (_H == 1)
    probability = positive / mass.sum(-1, keepdims=True)
    return np.where(probability >= 0.5 - _EPS, 1, -1).astype(np.int8)


def _next(posterior, errors, candidate, persistence):
    """Integrate the cost of both second replies conditional on the first one."""
    choices = []
    risk = np.zeros(len(posterior))
    for response in (1, -1):
        wrong = _H[:, candidate] != response
        prob = (1 - persistence) * np.where(wrong, 0.2, 0.8)
        prob += persistence * (wrong == errors)
        joint = posterior * prob
        changes = _edits(joint)
        choices.append(changes)
        # Each wrong label costs one, including when both need correction.
        mismatch = (changes[:, None, :] != _H).sum(-1)
        risk += (joint * mismatch).sum(-1)
    return risk, np.stack(choices)


def _plan(q, variant, response):
    """Return a selector and edits indexed by possible reply, before observing it."""
    errors = _H[:, variant] != response
    posterior = _first(q, errors)
    flat = _first(np.full_like(q, 0.5), errors)
    other = 1 - variant
    other_cost, independent = _next(posterior, errors, other, 0)
    repeat = [_next(posterior, errors, variant, rho) for rho in (0, 0.5)]
    second = np.full((9, len(q)), 1, np.int8)
    second[:2] = -1
    second[2:4] = 0
    edits = np.ones((2, 9, len(q), 2), dtype=np.int8)
    edits[:, 1] = _edits(posterior)
    edits[:, 4] = independent
    edits[:, 5, :, variant] = response
    edits[:, 5, :, other] = np.array([[1], [-1]])
    edits[:, 6] = _next(flat, errors, other, 0)[1]
    for j, (cost, actions) in enumerate(repeat):
        edits[:, 2 + j] = actions
        # Prefer the other input unless repeating improves risk beyond tolerance.
        better = other_cost - cost > _EPS
        second[7 + j, better] = 0
        edits[:, 7 + j] = np.where(better[None, :, None], actions, independent)
    return second, edits


def _replay(q):
    second = np.empty((4, 2, 2, 9, 16), np.int8)
    state = np.empty((4, 2, 2, 2, 9, 16), np.int8)
    policy, slot = np.indices((9, 16))
    for world, variant, error in np.ndindex(4, 2, 2):
        initial = _H[world]
        first = initial[variant] * (1 - 2 * error)
        select, edits = _plan(q[world], variant, first)
        second[world, variant, error] = select
        checked = np.where(select == 1, 1 - variant, variant)
        for noise in (0, 1):
            response = initial[checked] * (1 - 2 * noise)
            # The no-check and first-only edits ignore this response entirely.
            changes = edits[(response < 0).astype(int), policy, slot]
            negative = (changes * initial < 0).astype(int)
            state[world, variant, error, noise] = _IDS[
                negative[..., 0], negative[..., 1]
            ]
    return second, state


def reconstruct(past, fixed, index):
    """Return second actions, final orientation IDs and all 25 follow-up readers."""
    index = np.asarray(index)
    if index.shape not in ((128, 2), (128, 3)):
        raise ValueError("Expected group and language for 128 requests")
    route = index[:, :2]
    if (
        route.dtype.kind not in "iu"
        or not np.isin(route[:, 0], np.arange(8)).all()
        or not np.isin(route[:, 1], (0, 1)).all()
    ):
        raise ValueError("Invalid request route")
    slot = 2 * route[:, 0].astype(int) + route[:, 1].astype(int)
    if not (np.bincount(slot, minlength=16) == 8).all():
        raise ValueError("Expected eight requests per slot")
    q = _read(past, "q", (4, 16))
    if ((q < 0) | (q > 1)).any():
        raise ValueError("Invalid orientation probabilities")
    second, state = _replay(q)

    readers = _read(fixed, "readers", (6, 12, 128))
    for key in ("choice", "values"):
        _read(fixed, key, (2, 55, 128))
    bank = np.empty((2, 4, 25, 128), np.int8)
    bank[:, :, :23] = _bank(fixed, readers, True)[:, :4]
    for j, key in enumerate(("residual", "late"), 23):
        signs = _read(fixed, key, (2, 8, 128))
        if not np.isin(signs, (-1, 0, 1)).all():
            raise ValueError(f"Invalid {key} votes")
        bank[:, :, j] = signs[:, :4]
    decision = np.empty((2, 4, 2, 2, 2, 9, 25, 128), dtype=np.int8)
    for ticket, k in enumerate(slot):
        decision[..., ticket] = bank[..., ticket][:, state[..., k], :]
    return second, state, decision
