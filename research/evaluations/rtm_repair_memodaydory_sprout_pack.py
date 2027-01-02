"""Identical front-end bundle for both passes. No label or fitting modules."""

import sys
from pathlib import Path

import rtm_regex_alert as io
import rtm_repair_memodaydory_slope_pack as pack

EXTRA = [
    "slope_write",
    "head_conv",
    "head_gdp",
    "head_model",
    "row_model",
    "sprout_model",
    "sprout_collect",
]


def build(folder):
    pack.MODULES.extend(EXTRA)
    try:
        pack.build(folder, "train")
    finally:
        del pack.MODULES[-len(EXTRA) :]
    delta = folder / "delta.npz"
    if delta.exists():
        with (folder / "files.sha256").open("a") as f:
            print(io.sha(delta), "delta.npz", sep="  ", file=f)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
