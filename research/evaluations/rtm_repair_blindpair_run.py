"""R7154–55. Apply the fixed residual intervention to unseen operations."""

import sys
from pathlib import Path

import rtm_repair_blindpair_data as src
from rtm_repair_reliant_run import run


def collect(name, path, root, out, device="cuda"):
    run(
        name,
        path,
        root,
        out,
        device,
        source=src,
        base=7153,
        extended=True,
        followon=True,
    )


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
