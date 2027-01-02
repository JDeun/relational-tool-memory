"""R9372. Run the same confidence cost protocol on Gemma 4 E2B."""

import sys
from pathlib import Path

from rtm_repair_memodayconfidencecost_qwen import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True)
