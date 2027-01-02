"""R7370–71. Paired forward prediction with an independently selected inspection."""

import sys
from functools import partial
from pathlib import Path

import rtm_repair_forward_data as src
import rtm_repair_ruleprobe_run as old

LAYOUT = (
    "0 off, 1:5 relation, 5:9 fusion, 9:13 no probe, 13:17 random 0, 17:21 active 0, "
    "21:25 active 1, 25:29 random 1, 29:31 local flip then restore on active 0. "
    "Three additional sets of 24 ordinary requests: plain, explicitly gated and forced stale write."
)


def collect(name, path, root, out, device="cuda"):
    data = src.io.load(root / src.DEST.name, src.PINS[7369])
    run = partial(
        old.capture, general=data["general"], mass=data["mass"], reindex=data["reindex"]
    )
    old.base.run(
        name,
        path,
        root,
        out,
        device,
        source=src,
        base=7369,
        capture_fn=run,
        layout=LAYOUT,
    )


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
