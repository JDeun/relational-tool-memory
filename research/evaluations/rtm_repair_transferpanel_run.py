"""R7001/2. Replay corrections through the shared axes used at calibration."""

import sys
from pathlib import Path

import rtm_repair_glass_run as base
import rtm_repair_transferpanel_data as src

if __name__ == "__main__":
    base.run(
        sys.argv[1],
        *(Path(x) for x in sys.argv[2:5]),
        *sys.argv[5:],
        source=src,
        start=7000,
        physical="shared",
    )
