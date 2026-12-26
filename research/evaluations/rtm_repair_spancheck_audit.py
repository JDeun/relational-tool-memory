"""R7299. Independently refit nine usefulness models outside each panel."""

import numpy as np
from rtm_repair_fitcase_check import features
from rtm_repair_reliant_audit import _routes, _vote

_FULL = tuple(range(7))
_COLUMNS = (
    (0, 1, 2),
    (0, 1, 2, 7),
    _FULL,
    *(tuple(j for j in _FULL if j != drop) for drop in range(3, 7)),
    _FULL,
    _FULL,
)


def _lengths(pairs, rows):
    values = np.asarray(pairs)
    if values.shape != (rows, 2) or not all(isinstance(y, str) for y in values[:, 1]):
        raise ValueError("Expected literal output strings")
    return np.array([len(y) for y in values[:, 1]])


def _panel(data, hidden):
    slot, receipt = _routes(data)
    x, part = features(data, hidden)
    wanted = _lengths(data["example"], 128)[:, None]
    past = _lengths(data["historyExample"], 64).reshape(16, 4)[slot]
    left, right = past[:, :2], past[:, 2:]
    equal = left == right
    ratio = np.divide(
        (wanted - left) + (wanted - right),
        left - right,
        out=np.zeros_like(left, dtype=float),
        where=~equal,
    )
    # Apply the receipt and A/B display polarity to each signed projection.
    first = ratio.clip(-1, 1) * receipt[slot, :2]
    length = np.stack((first, -first), axis=1) * _vote(part)
    return np.concatenate((x, length[..., None]), axis=-1), part, equal


def _target(data, part):
    idx = np.asarray(data["index"])
    if idx.shape != (128, 3) or not np.isin(idx[:, 2], (0, 1)).all():
        raise ValueError("Missing binary training outcomes")
    reverse = idx[:, 2:3].astype(int) ^ np.arange(2)
    vote = _vote(part)
    return np.where(vote == 0, 0.5, (vote < 0) == reverse[..., None])


def _fit(x, y, equal):
    beta = np.zeros((9, 8))
    strata = {7: equal, 8: ~equal}
    for row, columns in enumerate(_COLUMNS):
        mask = strata.get(row, slice(None))
        design = x[mask][:, columns]
        if len(design) == 0:
            raise ValueError("Empty training stratum")
        penalty = np.sqrt(8) * np.eye(len(columns))[1:]
        system = np.vstack((design, penalty))
        rhs = np.pad(y[mask], (0, len(penalty)))
        beta[row, columns] = np.linalg.lstsq(system, rhs, rcond=None)[0]
    return beta


def rebuild(panels):
    """Use four panels for fitting and predict every row of the held panel."""
    panels = list(panels)
    if len(panels) != 5:
        raise ValueError("Expected five panels")
    values = [_panel(data, hidden) for data, hidden in panels]
    x, part, equal = map(np.stack, zip(*values, strict=True))
    target = np.stack([_target(data, part[i]) for i, (data, _) in enumerate(panels)])
    strata = np.broadcast_to(equal[:, :, None], part.shape)
    beta = []
    estimates = []
    for i in range(5):
        train = np.arange(5) != i
        b = _fit(x[train].reshape(-1, 8), target[train].ravel(), strata[train].ravel())
        beta.append(b)
        estimates.append((x[i] @ b.T).clip(0, 1))
    return {
        "beta": np.stack(beta),
        "u": np.stack(estimates),
        "part": part,
        "equal": equal,
    }
