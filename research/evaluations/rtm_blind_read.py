"""R6020/21. Frozen actor readouts without known reliability."""

import sys
from pathlib import Path

import rtm_polar_read as base

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    base.run(
        sys.argv[1],
        *(Path(x) for x in sys.argv[2:]),
        start=6020,
        label="blind",
        count=128,
        source="faa90b6861586a8d2ee4f77bd618ccdca6fc497736bfbc37051bffdcc9dfd028",
        registration="22de96eb8a6b53632fb8febb0a2a83dd4b359c33",
    )
