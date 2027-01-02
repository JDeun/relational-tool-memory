"""R7118–19. Run the two-site memory unchanged, then inspect the two missing states."""

import sys
from pathlib import Path

import rtm_repair_farbank_data as src
from rtm_repair_reliant_run import run


def collect(name, path, root, out, device="cuda"):
    run(name, path, root, out, device, source=src, base=7117, extended=True)


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
