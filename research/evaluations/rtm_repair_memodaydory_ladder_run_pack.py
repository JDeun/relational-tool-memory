"""Build the passive cohort reader with precomputed fold-specific memories."""

import sys
from pathlib import Path

import rtm_regex_alert as io
import rtm_repair_memodaydory_slope_pack as pack
from rtm_repair_memodaydory_probe_pack import EXTRA


def build(folder):
    additions = (
        *EXTRA,
        "grid_model",
        "ladder_model",
        "ladder_collect",
        "ladder_archive",
        "ladder_bridge",
        "ladder_route",
        "ladder_read",
        "ladder_pass",
    )
    pack.MODULES.extend(additions)
    try:
        pack.build(folder, "train")
    finally:
        del pack.MODULES[-len(additions) :]
    with (folder / "files.sha256").open("a") as f:
        print(io.sha(folder / "heads.npz"), "heads.npz", sep="  ", file=f)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
