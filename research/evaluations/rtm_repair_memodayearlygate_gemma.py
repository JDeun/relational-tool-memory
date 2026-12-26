"""R9522. Measure latency and memory through Gemma decisions."""

import sys
from pathlib import Path

from rtm_repair_memodayearlygate_qwen import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True)
