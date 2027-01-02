"""R6774/75. Record the two conservative-routing panels without scores."""

import sys
from pathlib import Path

import rtm_repair_gatehold_capture as previous

REG = "984dc014fa147644b1fdf1314e10d677e8fc848a"


def run(name, model, root, out):
    previous.collect(name, model, root, out, 6773, "cautious", REG, 136)


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:]))
