"""R7202–03. Repeat the frozen 44 interventions on independent operations."""

import sys
from pathlib import Path

import rtm_repair_repeatlate_data as src
from rtm_repair_latepair_run import LAYOUT, capture
from rtm_repair_reliant_run import run


def collect(name, path, root, out, device="cuda"):
    run(
        name,
        path,
        root,
        out,
        device,
        source=src,
        base=7201,
        capture_fn=capture,
        layout=LAYOUT,
    )


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
