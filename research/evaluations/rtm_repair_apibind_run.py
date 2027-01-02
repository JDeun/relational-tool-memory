"""R7412–13. Same 25 interventions as R7400, evaluated on new API calls."""

import sys
from pathlib import Path

import rtm_repair_apibind_data as src
from rtm_repair_keycopy_run import run_pair


def run(name, path, root, out, device="cuda"):
    return run_pair(src, 7411, name, path, root, out, device)


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])
