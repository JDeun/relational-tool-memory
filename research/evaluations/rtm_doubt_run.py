"""R6013/14. Reapply the fixed checkpoint to the lower-confidence role evidence."""

import sys
from pathlib import Path

import rtm_patch_run as base

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    base.run(
        sys.argv[1],
        *(Path(x) for x in sys.argv[2:]),
        start=6013,
        label="doubt",
        source="2cad7587f4a9ff7e415d25bd5db565bf1f667a1dd4e281049c642d3a22c64e2d",
        registration="2caafd0b95e6bfecd37fe741f7221479b1d29950",
    )
