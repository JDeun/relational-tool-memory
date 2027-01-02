"""R7308. Check leave-one-panel-out diagonal readers and signed agreement."""

import numpy as np
from rtm_repair_grounded_check import _contrast, _solve
from rtm_repair_reliant_audit import _read, _routes, _vote
from rtm_repair_reweigh_check import _ORIENTATIONS


def refit(panels):
    """Build each Cholesky system from the other four panels' contributions."""
    gram, rhs = [], []
    for data, hidden in panels:
        slot, receipt = _routes(data)
        index = np.asarray(data["index"])
        if index.shape != (128, 3) or not np.isin(index[:, 2], [0, 1]).all():
            raise ValueError("Missing training outcomes")
        z = _contrast(hidden, data["order"])
        x = z.reshape(-1, z.shape[-1])
        # A simultaneous sign change in a row and its target cancels the
        # display polarity and moves each stored sign into the target.
        aligned = (1 - 2 * index[:, 2:3].astype(int)) * receipt[slot, :2]
        y = np.repeat(aligned, 2, axis=0).ravel()
        gram.append(x.T @ x)
        rhs.append(x.T @ y)
    if len(gram) != 5 or len({v.shape for v in rhs}) != 1:
        raise ValueError("Expected five panels with the same hidden width")
    fits = []
    for held in range(5):
        train = [i for i in range(5) if i != held]
        a = sum(gram[i] for i in train)
        b = sum(rhs[i] for i in train)
        fits.append(_solve(a, b))
    return np.stack(fits)


def project(data, hidden, readers):
    """Check agreement for each orientation and display separately."""
    slot, receipt = _routes(data)
    z = _contrast(hidden, data["order"])
    weights = _read({"w": readers}, "w", (6, z.shape[-1]))
    # Clipping is odd, so polarity may be applied after clipping each case.
    votes = (z @ weights.T).clip(-1, 1)
    votes *= receipt[slot, None, :2, None]
    votes[:, 1] *= -1
    mean = np.einsum("tdvr,sv->rstd", votes, _ORIENTATIONS) / 2
    unanimous = abs(_vote(mean).sum(axis=0)) == 6
    return mean, unanimous
