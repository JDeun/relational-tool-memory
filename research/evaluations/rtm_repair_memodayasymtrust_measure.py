"""R9732. Time three lookup strategies with one common posterior table."""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodayasymtrust_data as m
import rtm_repair_memodaycopyplan_data as basis
import rtm_repair_memodayscalelog_data as source
from rtm_repair_memodaycopyplan_measure import measure, policies
from rtm_repair_memodaytwincache_data import generate


def inputs(route, seed):
    bank = generate(route, seed)
    draw = np.random.default_rng(seed + 1).integers(4, size=(512, 32))
    mask = draw[:, None, :] < np.arange(1, 4)[:, None]
    a, b = bank["cache"][:, 0], bank["cache"][:, 1]
    cache = np.where(mask[:, :, None, None, :], b[:, None], a[:, None])
    return {**bank, "mask": mask, "cache": cache}


def main(dest):
    out = dest / m.file(9732, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    bank = inputs(source.read(9329)["route"], 973201)
    observed = measure(bank, *policies(basis.read(9668)), seed=973203)
    m.io.save(
        out,
        m.meta(
            9732,
            [9329, 9668],
            "Paired rates .25, .5, .75 on fresh histories, site copy draw, twin, phase and policy. Wall and process ns include the common probability lookup. No table construction in timing.",
            seed=973201,
            mask_seed=973202,
            order_seed=973203,
            policies=basis.PLANS,
            sqlite=sqlite3.sqlite_version,
        ),
        {**bank, **observed},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
