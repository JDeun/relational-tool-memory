"""R8057–58. Reapply the joint and local writes immediately before each field."""

import sys
from pathlib import Path

import numpy as np
import rtm_repair_memoquotanear_data as data
from rtm_repair_memoquotaact_run import run
from rtm_repair_memoquotapair_layer import Memory


def positions(arrays):
    width = arrays["tokens"].shape[-1]
    if width - 5 <= arrays["positions"][-1]:
        raise ValueError("Overlapping receipt and request")
    return np.arange(width - 5, width - 1)


if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        source=data,
        base=8056,
        memory_type=Memory,
        placement=positions,
    )
