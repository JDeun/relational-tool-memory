"""Build the passive cohort reader without record outcomes or label joins."""

import sys
from pathlib import Path

import rtm_repair_memodaydory_slope_pack as pack
from rtm_repair_memodaydory_probe_pack import EXTRA


def build(folder):
    additions = (*EXTRA, "grid_model", "ladder_model", "ladder_collect")
    pack.MODULES.extend(additions)
    try:
        pack.build(folder, "train")
    finally:
        del pack.MODULES[-len(additions) :]


if __name__ == "__main__":
    build(Path(sys.argv[1]))
