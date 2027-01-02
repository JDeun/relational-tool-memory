"""R8485/86. Replay the frozen third-probe readers on an independent panel."""

import sys
from pathlib import Path

import rtm_repair_memodayrepeat_data as data
from rtm_repair_memodaythird_run import run

if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        dataset=data,
        base=8483,
    )
