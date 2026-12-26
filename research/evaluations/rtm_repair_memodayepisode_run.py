"""R8669/70. Apply relative delivery evidence before choosing either date."""

import sys
from pathlib import Path

import rtm_repair_memodayepisode_data as data
from rtm_repair_memodayepisode_sql import factors
from rtm_repair_memodaystatus_run import run

if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        config=data,
        first=8667,
        history=factors,
    )
