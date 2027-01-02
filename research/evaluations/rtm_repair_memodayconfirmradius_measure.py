"""R9717. Time three lookup strategies with one common posterior table."""

import sqlite3
import sys
from pathlib import Path

import rtm_repair_memodayconfirmradius_data as m
import rtm_repair_memodaycopyplan_data as basis
import rtm_repair_memodayscalelog_data as source
from rtm_repair_memodaycopyplan_measure import inputs, measure, policies


def main(dest):
    out = dest / m.file(9717, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    bank = inputs(source.read(9329)["route"], 971701)
    observed = measure(bank, *policies(basis.read(9668)), seed=971703)
    m.io.save(
        out,
        m.meta(
            9717,
            [9329, 9668],
            "Paired histories, site copy draw, twin, phase and policy. Wall and process ns include the common probability lookup. No table construction in timing.",
            seed=971701,
            mask_seed=971702,
            order_seed=971703,
            policies=basis.PLANS,
            sqlite=sqlite3.sqlite_version,
        ),
        {**bank, **observed},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
