"""Include just the common runtime, controls and frozen panel C worker."""

import sys
from pathlib import Path

import rtm_repair_memodaydory_slope_pack as pack

EXTRA = [
    "head_conv",
    "head_gdp",
    "head_model",
    "row_model",
    "shadow_scalar",
    "shadow_model",
    "flow_model",
    "flow_run",
]


def build(folder):
    pack.MODULES.extend(EXTRA)
    try:
        pack.build(folder, "dev")
    finally:
        del pack.MODULES[-len(EXTRA) :]


if __name__ == "__main__":
    build(Path(sys.argv[1]))
