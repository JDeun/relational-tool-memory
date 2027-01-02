"""Deterministic training A bundle, without layouts, targets or fit code for this head."""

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
    "cut_model",
    "field_model",
    "field_forward",
    "field_pass",
]


def build(folder):
    pack.MODULES.extend(EXTRA)
    try:
        pack.build(folder, "train")
    finally:
        del pack.MODULES[-len(EXTRA) :]
    with (folder / "files.sha256").open("a") as stream:
        print(io.sha(folder / "params.npz"), "params.npz", sep="  ", file=stream)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
