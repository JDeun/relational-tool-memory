"""R6968/69. Capture the signed-order read and actual correction replays."""

import sys
from pathlib import Path

import rtm_repair_anchorway_data as src
from rtm_repair_relaytest_run import run

if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(x) for x in sys.argv[2:5]),
        *sys.argv[5:],
        study=src,
        start=6967,
        reverse=True,
    )
