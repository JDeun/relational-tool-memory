"""R6024/25. Intervene with frequency estimates from independent adjudications."""

import sys
from pathlib import Path

import rtm_patch_run as base

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    base.run(
        sys.argv[1],
        *(Path(x) for x in sys.argv[2:]),
        start=6024,
        label="blindread",
        source="b27e2f0a8d68453599eb3b606cc36e333bacb78598f885e11309799ecdebc6e9",
        registration="22de96eb8a6b53632fb8febb0a2a83dd4b359c33",
    )
