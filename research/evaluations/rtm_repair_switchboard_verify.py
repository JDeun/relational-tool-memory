"""Replay switchboard choices and receipts without running services or policies."""

from itertools import permutations

import numpy as np

BASE = (6, 12, 96)
SHAPE = (3, 5, *BASE)
MAPS = np.array(list(permutations(range(4))))
PRIOR = np.array([0.85, *([0.115 / 23] * 23), 0.035])
TIE = 1e-12


def _array(table, key, shape, kinds, low=None, high=None):
    a = np.asarray(table[key])
    if a.shape != shape or a.dtype.kind not in kinds:
        raise ValueError(f"Invalid {key} shape or type")
    if low is not None and not ((a >= low) & (a <= high)).all():
        raise ValueError(f"Out-of-range {key}")
    return a


def _inputs(w, alternative=None):
    shape = (*BASE, 4)
    source = _array(w, "source", shape, "iu", 0, 1)
    seen = _array(w, "seen", shape, "iu", 0, 1)
    fresh = _array(w, "fresh", shape, "iu", 0, 1)
    variant = _array(w, "variant", BASE, "iu", 0, 3)
    route = _array(w, "route", (5, *shape), "iu", 0, 4)
    start = _array(w, "onset", BASE[:2], "iu", 17, 24)
    end = _array(w, "end", BASE[:2], "iu", 67, 74)
    t = np.arange(96)
    changing = (start[..., None] <= t) & (t < end[..., None])
    for scenario in range(5):
        for path in range(12):
            one = path % 2
            target = np.arange(4)
            if scenario == 1:
                target ^= 2
            elif scenario == 2:
                target[one::2] = target[one::2][::-1].copy()
            elif scenario == 3:
                target[:] = 4
            elif scenario == 4:
                target = target % 2 + 2 * one
            if alternative is not None:
                if alternative.shape != (5, 6, 12, 4):
                    raise ValueError("Wrong alternative route plan")
                target = alternative[scenario, :, path, None, :]
            expected = np.where(changing[:, path, :, None], target, np.arange(4))
            np.testing.assert_array_equal(route[scenario, :, path], expected)

    book = _array(w, "book", (6, 4, 4, 2), "U")
    raw = _array(w, "pastRaw", shape, "U")
    if np.any(book[..., 0] == book[..., 1]):
        raise ValueError("Ambiguous receipt")
    family = np.arange(6)[:, None, None]
    for j in range(4):
        expected = book[family, variant, j % 2, source[..., j]]
        np.testing.assert_array_equal(raw[..., j], expected)
        decoded = raw[..., j] == book[family, variant, j % 2, 1]
        np.testing.assert_array_equal(seen[..., j], decoded)
    return seen, route, fresh, variant, book


def _codes(x, state):
    """Marginalize the two service codes separately over the joint wiring."""
    for service in (0, 1):
        left, right = MAPS[:, service * 2 : service * 2 + 2].T
        code = 2 * x[..., left] + x[..., right]
        masses = np.stack(
            [(state[..., :24] * (code == value)).sum(-1) for value in range(4)],
            axis=-1,
        )
        masses += state[..., 24, None] / 4
        np.testing.assert_allclose(masses.sum(-1), 1, atol=TIE, rtol=0)
        yield np.argmax(masses.max(-1, keepdims=True) - masses <= TIE, axis=-1)


def _choose(x, prior, cell):
    """Balance bit counts or posterior-weighted response probabilities."""
    order = np.array([-1, *((cell + j) % 4 for j in range(4))])
    inputs = x[..., None, :] ^ (order[:, None] == np.arange(4))
    count = abs(inputs.sum(-1, dtype=int) - 2)
    fixed = order[count.argmin(-1)]
    # Only the adaptive policy's pre-query marginal on this output is needed.
    source = np.stack(
        [prior[..., :24][..., MAPS[:, cell] == j].sum(-1) for j in range(4)],
        axis=-1,
    )
    chance = 0.5 * prior[..., 24, None] + np.einsum(
        "wfpj,fpaj->wfpa", source, 0.01 + 0.98 * inputs
    )
    distance = abs(chance - 0.5)
    adaptive = order[(distance - distance.min(-1, keepdims=True) <= TIE).argmax(-1)]
    return np.stack(
        [np.full_like(adaptive, -1), np.broadcast_to(fixed, adaptive.shape), adaptive]
    )


def check(w, u, *, alternative=None):
    """Verify precheck distributions, both service decisions and one call per step."""
    seen, route, fresh, variant, book = _inputs(w, alternative)
    flip = _array(u, "flip", SHAPE, "i", -1, 3)
    reply = _array(u, "reply", SHAPE, "iu", 0, 1)
    raw = _array(u, "raw", SHAPE, "U")
    saved = _array(u, "state", (*SHAPE, 25), "f", 0, 1)
    codes = _array(u, "codes", (3, 4, *SHAPE[1:], 2), "iu", 0, 3)
    np.testing.assert_allclose(saved.sum(-1), 1, atol=TIE, rtol=0)
    original = 2 * seen[..., ::2] + seen[..., 1::2]
    np.testing.assert_array_equal(codes[:, 0], np.broadcast_to(original, (*SHAPE, 2)))

    error = np.zeros(SHAPE[:-1])
    paid = np.zeros(SHAPE[:-1], dtype=int)
    state = np.broadcast_to(PRIOR, (*SHAPE[:-1], 25))
    family = np.arange(6)[:, None]
    for t in range(96):
        x = seen[..., t, :]
        error = np.maximum(error, abs(saved[..., t, :] - state).max(-1))
        if error.max() > TIE:
            raise ValueError(f"Wrong state before purchase {t}")
        for j, expected in enumerate(_codes(x, state)):
            np.testing.assert_array_equal(codes[:, 3, ..., t, j], expected)
        cell = t % 4
        choice = _choose(x, state[2], cell)
        np.testing.assert_array_equal(flip[..., t], choice)

        # The actual wiring is consulted only after the choices have been fixed.
        link = route[..., t, cell]
        bit = np.broadcast_to(fresh[..., t, cell], choice.shape).copy()
        for j in range(4):
            bit = np.where(link == j, x[..., j] ^ (choice == j), bit)
        table = book[family, variant[..., t], 2 + cell % 2]
        receipt = np.where(bit, table[..., 1], table[..., 0])
        np.testing.assert_array_equal(raw[..., t], receipt)
        decoded = raw[..., t] == table[..., 1]
        np.testing.assert_array_equal(reply[..., t], decoded)
        paid += 1

        # No access to the wiring, fresh bits or future replies in this update.
        source = MAPS[:, cell]
        sent = x[..., source] ^ (choice[..., None] == source)
        mass = state.copy()
        mass[..., :24] *= np.where(sent == decoded[..., None], 0.99, 0.01)
        mass[..., 24] *= 0.5
        state = PRIOR / 32 + (31 / 32) * mass / mass.sum(-1, keepdims=True)
    return {"error": error, "paid": paid}
