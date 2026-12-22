"""R8030–31. Replay the same interventions on the paired example."""

import sys
from pathlib import Path

import rtm_repair_memolaneexample_data as data
from rtm_repair_memolane_run import run

if __name__ == "__main__":
    run(
        sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:], p=data, base=8029
    )
