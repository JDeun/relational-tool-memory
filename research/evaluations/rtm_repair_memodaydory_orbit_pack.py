"""Only the frozen Dory runtime, learned heads and measured history go to GB10."""

import sys
from pathlib import Path

import rtm_regex_alert as io
import rtm_repair_memodaydory_slope_pack as pack

EXTRA = (
    "slope_write",
    "slope_eval",
    "head_conv",
    "head_gdp",
    "head_model",
    "row_model",
    "site_fit",
    "cohort_fit",
    "probe_signal",
    "probe_legacy",
    "probe_model",
    "probe_pass",
    "shift_signal",
    "orbit_model",
    "orbit_signal",
    "shift_recheck",
    "orbit_pass",
)


def build(folder):
    pack.MODULES.extend(EXTRA)
    try:
        pack.build(folder, "train")
    finally:
        del pack.MODULES[-len(EXTRA) :]
    with (folder / "files.sha256").open("a") as f:
        for name in ("heads.npz", "readout.npz", "params.npz"):
            print(io.sha(folder / name), name, sep="  ", file=f)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
