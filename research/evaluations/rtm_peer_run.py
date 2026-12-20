"""R6034/35. Intervene with role evidence from a diagnosed mismatch."""

import sys
from pathlib import Path

import rtm_patch_run as base

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    base.run(
        sys.argv[1],
        *(Path(x) for x in sys.argv[2:]),
        start=6034,
        label="peerread",
        source="113b120fdf93f89d221c1afaf36fd2c3bea0f3979721587aa9aaa874c4974601",
        registration="159a1f42f435c565263af390b1dcb8d9528707c7",
    )
