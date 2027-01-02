"""R9661. Measure the frozen Gemma writers."""

import sys
from pathlib import Path

from rtm_repair_memodaytrustscale_qwen import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True)
