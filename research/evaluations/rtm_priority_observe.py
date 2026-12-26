"""R5895. Observe only the compound code. Integrate out the latent priority and mapping."""

from itertools import product

import numpy as np
import rtm_priority_trial as trial
import rtm_retrieval_nonlinear as ext

REG = ext.REG
io = ext.io
DEST = ext.base.data.prior.file(5895, "priority-observe")


def model(observed):
    if observed.shape != (2, 2, 2, 12) or not np.isin(observed, (0, 1)).all():
        raise ValueError(
            "Expected two directions, two orderings, two mappings and twelve tools"
        )
    table = observed[0, :, :, 0]
    np.testing.assert_array_equal(
        observed, np.broadcast_to(table[:, :, None], observed.shape)
    )
    np.testing.assert_array_equal(table, [[0, 1], [1, 0]])
    joint = np.outer([0.75, 0.25], [0.75, 0.25])
    mass = np.array([joint[table == o].sum() for o in range(2)])
    conditional = np.stack([joint * (table == o) / mass[o] for o in range(2)])
    q = conditional[:, :, 1].sum(-1)
    np.testing.assert_allclose(q, [0.1, 0.5], rtol=0, atol=1e-15)
    grid = np.array(list(product((0, 1), repeat=12)), np.uint8)
    weight = mass[grid].prod(axis=-1)
    np.testing.assert_allclose(weight.sum(), 1, rtol=0, atol=1e-14)
    np.testing.assert_allclose(weight @ grid, mass[1], rtol=0, atol=1e-14)
    return {
        "world": joint,
        "alert": mass,
        "conditional": conditional,
        "q": q,
        "grid": grid,
        "weight": weight,
    }


def report():
    records = trial.observe()
    return {
        "run": 5895,
        "registration": REG,
        "observations": ext.base.OBS,
        "columns": trial.INITIAL_COLUMNS,
        "axes": "observed = historical orientation,priority,code flip,tool. conditional = observed bit,priority,code flip.",
    }, {**records, **model(records["observed"])}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
