"""R8036–37. Replay with lane and amount placeholders."""

import sys
from pathlib import Path

import rtm_repair_memolaneblank_data as data
from rtm_repair_memolane_run import run

if __name__ == "__main__":
    run(
        sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:], p=data, base=8035
    )
