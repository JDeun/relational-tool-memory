"""Run the unchanged correction benchmark with separate random streams."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_jasperrobin as runner

CPU = range(153101001, 153101004)
if __name__ == "__main__":
    runner.CPU = CPU
    if sys.argv[1:] == ["measure"]:
        print(json.dumps(runner.measure(), sort_keys=True, allow_nan=False))
    elif len(sys.argv) == 3 and sys.argv[1] == "verify":
        runner.verify(json.loads(Path(sys.argv[2]).read_text()))
        print("verified")
    else:
        raise ValueError("specify measure or verify")
