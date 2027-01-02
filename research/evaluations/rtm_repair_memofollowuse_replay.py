"""R8181. Independently project the latent worlds onto frozen follow-up actions."""

import numpy as np
from rtm_repair_memolinkexpand_replay import _ANSWER, _PROJECT, _RULE, _S, _best

_N = 8192
_TOL = 1e-12


def _validate(h, bits, actions, nxt, y):
    for name, x, shape, low, high in (
        ("bits", bits, (128, 8, 5), 0, 1),
        ("actions", actions, (2, 128, 8, 20), 0, 1),
        ("nxt", nxt, (_N,), 1, 3),
        ("probe", h["probe"], (_N, 6, 3), 0, 6),
        ("answer", h["answer"], (_N, 6, 3), 0, 1),
        ("current", h["current"], (_N, 6), 0, 3),
        ("future", h["future"], (_N, 6, 3), 0, 3),
        ("index", y["index"], (_N,), 0, 127),
        ("nextState", y["nextState"], (_N,), 1, 3),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < low).any()
            or (x > high).any()
        ):
            raise ValueError(name)
    for name, x, shape in (
        ("prob", h["prob"], (_N, 4)),
        ("posterior", h["posterior"], (_N, 6, 8)),
        ("mass", y["mass"], (_N, 2, 6, 3, 4)),
    ):
        if (
            x.shape != shape
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (np.abs(x.sum(-1) - 1) > _TOL).any()
        ):
            raise ValueError(name)
    if y["answers"].shape != (2, _N, 2, 2, 6, 3, 20) or y["answers"].dtype != np.bool_:
        raise ValueError("answers")
    if (
        not (h["probe"][..., :2] == [2, 3]).all()
        or not np.isin(h["probe"][..., 2], (0, 1, 4, 5, 6)).all()
    ):
        raise ValueError("probe schedule")


def _lookup(bits, actions):
    # Independently restore the shuffled rows to quantity, main and partner
    # order. Each sentence needs exactly one row per three-bit key.
    main = bits[..., 0] != bits[..., 1]
    ally = bits[..., 2] != bits[..., 3]
    code = 4 * bits[..., 4] + 2 * main + ally
    if not (np.sort(code, axis=1) == np.arange(8)).all():
        raise ValueError("Missing or repeated tool state")
    order = code.argsort(axis=1)
    sorted_actions = np.take_along_axis(actions, order[None, ..., None], axis=2)
    # Collapse model, quantity and reader into the final matrix dimension.
    table = sorted_actions.reshape(2, 128, 2, 4, 20)
    return table.transpose(1, 3, 0, 2, 4).reshape(128, 4, 80).astype(np.float64)


def _distributions(h, rows, nxt):
    query = h["probe"][rows, :, 2]
    reply = h["answer"][rows, :, 2]
    known = _ANSWER[query % 2] == reply[..., None]
    keep = (query[..., None] >= 4) | known
    # Probes 4, 5 and 6 were already incorporated into the rule posterior.
    # Only 0 and 1 can restrict the source state.
    weight = h["prob"][rows][:, None, _S] * keep
    weight *= h["posterior"][rows][:, :, _RULE]
    norm = weight.sum(axis=-1, keepdims=True)
    if (norm <= 0).any():
        raise ValueError("Impossible source reply")
    projected = ((weight / norm) @ _PROJECT).reshape(len(query), 6, 4, 4)
    modes = _best(projected)
    np.testing.assert_array_equal(h["current"][rows], modes[..., 0], err_msg="current")
    np.testing.assert_array_equal(h["future"][rows], modes[..., 1:], err_msg="future")
    later = projected[np.arange(len(query)), :, nxt[rows]]
    joint = np.stack((projected[..., 0, :], later), axis=1)
    matrix = joint.reshape(len(query), 2, 6, 2, 2)
    independent = matrix.sum(-1)[..., :, None] * matrix.sum(-2)[..., None, :]
    point = np.eye(4)[_best(joint)]
    return np.stack((point, independent.reshape(joint.shape), joint), axis=-2)


def replay(h, bits, actions, nxt, y):
    """Verify assignment, source updates and each binary decision in small blocks."""
    _validate(h, bits, actions, nxt, y)
    rng = np.random.default_rng(817901)
    index = np.concatenate([rng.permutation(128) for _ in range(64)])
    np.testing.assert_array_equal(y["index"], index, err_msg="index")
    np.testing.assert_array_equal(y["nextState"], nxt, err_msg="nextState")
    table = _lookup(bits, actions)
    result = np.empty_like(y["answers"])
    for start in range(0, _N, 128):
        rows = slice(start, start + 128)
        mass = _distributions(h, rows, nxt)
        np.testing.assert_allclose(
            y["mass"][rows], mass, rtol=0, atol=_TOL, err_msg="mass"
        )
        probabilities = mass.reshape(128, 36, 4) @ table[index[rows]]
        selected = (probabilities > 0.5 + _TOL).reshape(128, 2, 6, 3, 2, 2, 20)
        block = selected.transpose(4, 0, 1, 5, 2, 3, 6)
        np.testing.assert_array_equal(y["answers"][:, rows], block, err_msg="answers")
        result[:, rows] = block
    return result
