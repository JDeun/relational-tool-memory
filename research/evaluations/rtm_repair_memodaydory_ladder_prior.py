"""Conditional relevance of each observed context to one unseen input."""

from math import fsum

import numpy as np
from rtm_repair_memodaydory_grid_bayes import _index, posterior
from rtm_repair_memodaydory_grid_memory import _controls, _trust


def derive(records, x):
    """Return raw controls and five relevance columns in ascending context order.

    The setting axis follows actual option IDs 0, 1 regardless of display order.
    The relation mass is a subset of the individual mass, without renormalization.
    """
    x = _index(x, 8)
    if not isinstance(records, (list, tuple)) or len(records) != 10:
        raise ValueError("Expected five paired observations")
    rows = []
    for row in records:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError("Expected (context, option, Boolean outcome)")
        c, k, y = row
        rows.append((_index(c, 8), _index(k, 2), y))
    contexts = sorted({c for c, _, _ in rows})
    if len(contexts) != 5 or x in contexts:
        raise ValueError("Expected five distinct inputs and a withheld query")
    # Validate outcomes and reject duplicate keys before assembling the columns.
    joint = posterior(rows, x)
    rows.sort()
    signed = np.array([1.0 if y else -1.0 for _, _, y in rows]).reshape(5, 2).T
    change = (signed[0] != signed[1]).astype(np.int64)
    individual = np.empty(5)
    relation = np.empty(5)
    mass = joint["mass"]
    for j, c in enumerate(contexts):
        matching = [m for m in range(16) if ((m >> 1) & (c ^ x)) == 0]
        individual[j] = fsum(mass[m] for m in matching)
        relation[j] = fsum(mass[m] for m in matching if (m & 1) == change[j])

    near, ridge = _controls(rows, x)
    single = np.array([posterior(rows, x, setting=k)["scores"][k] for k in (0, 1)])
    return {
        "individual": individual,
        "relation": relation,
        "signed": signed,
        "change": change,
        "tau": np.asarray(_trust(rows), dtype=np.float64),
        "score": joint["scores"],
        "single": single,
        "near": near,
        "ridge": ridge,
        "frequency": signed.mean(axis=1),
        "majority": np.full(2, signed.mean()),
    }
