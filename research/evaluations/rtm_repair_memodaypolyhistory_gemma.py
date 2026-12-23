"""R9427. Repeat the continuous trust replay on Gemma 4 E2B."""

import sys
from pathlib import Path

from rtm_repair_memodaypolyhistory_qwen import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True)
