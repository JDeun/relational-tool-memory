"""R8950–51. Reuse the unchanged R8943–44 runtime on the unopened panel."""

import sys
from pathlib import Path

import rtm_repair_memodaynewexit_data as data
from rtm_repair_memodaybudgetexit_run import collect, layer, run

if __name__ == "__main__":
    run(
        sys.argv[1],
        *(Path(s) for s in sys.argv[2:5]),
        *sys.argv[5:],
        study=data,
        base=8948,
        capture=collect,
        block=lambda net: layer.depth(net)[1],
        layout="R8943–44 frozen five paths for the new 64 policies. Reported request ms include first writes. Device energy mJ per block, extra allocation bytes, tokens include padding.",
    )
