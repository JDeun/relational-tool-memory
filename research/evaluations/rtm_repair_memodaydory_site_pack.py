"""Deterministic source bundle for text-only training A endpoint collection."""

import sys
from pathlib import Path

import rtm_repair_memodaydory_slope_pack as pack

EXTRA = [
    "slope_write",
    "head_conv",
    "head_gdp",
    "head_model",
    "row_model",
    "site_model",
    "site_run",
]


def build(folder):
    pack.MODULES.extend(EXTRA)
    try:
        pack.build(folder, "train")
    finally:
        del pack.MODULES[-len(EXTRA) :]


if __name__ == "__main__":
    build(Path(sys.argv[1]))
