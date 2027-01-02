"""R7142–43. Residual episode writes on the second request panel."""

import sys
from pathlib import Path

import rtm_repair_followon_data as src
from rtm_repair_reliant_run import run


def collect(name, path, root, out, device="cuda"):
    run(
        name,
        path,
        root,
        out,
        device,
        source=src,
        base=7141,
        extended=True,
        followon=True,
    )


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
