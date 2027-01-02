"""R7355–56. Frozen penultimate writes with single-use, partial and rotated reads."""

import sys
from functools import partial
from pathlib import Path

import rtm_repair_rulefresh_data as src
import rtm_repair_ruleprobe_run as old

LAYOUT = (
    "0 off, 1:5 relation, 5:9 fusion, 9:13 partial, 13:17 reuse, 17:21 exact single use, "
    "21:25 rotated, 25:29 reuse after probe swap, 29:31 local flip then restore of single use. "
    "Three additional sets of 24 ordinary requests: plain, explicitly gated and forced stale write."
)


def collect(name, path, root, out, device="cuda"):
    data = src.io.load(root / src.DEST.name, src.PINS[7354])
    run = partial(
        old.capture,
        general=data["general"],
        mass=src.stages(data, "mass"),
        reindex=data["reindex"],
    )
    old.base.run(
        name,
        path,
        root,
        out,
        device,
        source=src,
        base=7354,
        capture_fn=run,
        layout=LAYOUT,
    )


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
