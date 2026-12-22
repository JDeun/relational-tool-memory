"""R8063–64. Repeat both placements with the regrouped quantity steps."""

import sys
from pathlib import Path

import rtm_repair_memoquotabatch_data as data
from rtm_repair_memoquotaact_run import run
from rtm_repair_memoquotanear_run import positions
from rtm_repair_memoquotapair_layer import Memory

if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        source=data,
        base=8062,
        memory_type=Memory,
        placement=positions,
    )
