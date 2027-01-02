"""Fold-local fit and immutable records for the layer-six sparse intervention."""

import sys
from math import fsum
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_grid_bayes import posterior
from rtm_repair_memodaydory_grid_memory import _trust
from rtm_repair_memodaydory_ladder_archive import passive
from rtm_repair_memodaydory_ladder_bridge import fit as bridge
from rtm_repair_memodaydory_ladder_text import contexts
from rtm_repair_memodaydory_ladder_train import labels
from rtm_repair_memodaydory_recap_fit import balanced
from rtm_repair_memodaydory_site_fit import _unit

SOURCE = "rtm-dory2-ladder-f86cbe711"
REVISIONS = ("active", "edited", "withdrawn", "restored")


def memory(xs, outcomes, i, stage):
    if type(i) is not int or i not in range(6) or stage not in REVISIONS:
        raise ValueError("Unrecognized context or revision")
    if (
        outcomes.shape != (6, 2)
        or outcomes.dtype != np.bool_
        or len(xs) != 6
        or len(set(xs)) != 6
    ):
        raise ValueError("Expected six paired observations")
    ids = [j for j in range(6) if j != i]
    target = int(xs[i])
    first = ids[0]
    records = {(j, k): bool(outcomes[j, k]) for j in ids for k in (0, 1)}
    saved = records[first, 0]
    if stage != "active":
        records[first, 0] = not saved
        if stage != "edited":
            del records[first, 0]
            if stage == "restored":
                records[first, 0] = saved
    rows = [(int(xs[j]), k, v) for (j, k), v in sorted(records.items())]
    mass = posterior(rows, target)["mass"]
    weights = np.zeros((2, 6))
    signs = np.zeros((2, 6))
    eligible = np.zeros(6)
    for j in ids:
        if (j, 0) not in records:
            continue
        eligible[j] = 1
        change = int(records[j, 0] != records[j, 1])
        signs[:, j] = [1.0 if records[j, k] else -1.0 for k in (0, 1)]
        weights[change, j] = fsum(
            mass[m]
            for m in range(change, 16, 2)
            if ((m >> 1) & (int(xs[j]) ^ target)) == 0
        )
    totals = weights.sum(-1)
    pooled = eligible / eligible.sum()
    means = np.divide(
        weights,
        totals[:, None],
        out=np.stack([pooled, pooled]),
        where=totals[:, None] > 0,
    )
    votes = (means @ signs.T).T
    votes[:, totals == 0] = 0
    return {
        "coeff": means.astype(np.float32),
        "pooled": pooled.astype(np.float32),
        "prob": (totals / totals.sum()).astype(np.float32),
        "vote": votes.astype(np.float32),
        "trust": np.float32(_trust(rows)),
        "mass": mass,
    }


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def fit(h, y, t, xs):
    if (
        type(t) is not int
        or t not in range(8)
        or h.ndim != 6
        or h.shape[:-1] != (5, 8, 6, 2, 2)
        or h.dtype != np.float32
    ):
        raise ValueError("Expected the five passive captures with eight tool groups")
    if y.shape != (8, 6, 2) or y.dtype != np.bool_:
        raise ValueError("Bad training labels")
    keep = np.arange(8) != t
    width = h.shape[-1]

    def other(site):
        return h[site, keep].reshape(-1, width)

    read = balanced(
        _unit(other(4).astype(float)),
        np.broadcast_to(y[keep, :, None, :], (7, 6, 2, 2)).ravel(),
    )
    result = {**bridge(other(1), other(2)), "read": read, "labels": y[keep].copy()}
    for stage in REVISIONS:
        prior = stack([memory(xs, y[t], i, stage) for i in range(6)])
        result.update({stage + "_" + k: v for k, v in prior.items()})
    for k in prior:
        if result["active_" + k].tobytes() != result["restored_" + k].tobytes():
            raise ArithmeticError("Bad restoration")
    return result


def build(root):
    h, _ = passive(root / SOURCE)
    y = labels(root)
    return stack([fit(h, y, t, xs) for t, xs in enumerate(contexts())])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    dest = folder / "heads.npz"
    if dest.exists():
        raise FileExistsError(dest)
    p = build(folder.parent)
    if not all(np.isfinite(a).all() for a in p.values()):
        raise ArithmeticError("Nonfinite fold coefficient")
    with dest.open("xb") as stream:
        np.savez(stream, **p)
    print(io.sha(dest))
