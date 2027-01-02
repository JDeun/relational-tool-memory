"""R7019/20. Capture three language conditions on one frozen backbone."""

import sys
from pathlib import Path

import rtm_repair_glass_run as base


def run(name, path, root, out, device="cuda", *, source=None):
    if source is None:
        import rtm_repair_langpair_data as source

    base.run(
        name,
        path,
        root,
        out,
        device,
        source=source,
        start=7018,
        physical="shared",
        modes=("shared", "blank"),
        panels=3,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])
