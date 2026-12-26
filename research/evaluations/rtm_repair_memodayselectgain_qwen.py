"""R9591. Measure the frozen qwen control or test states."""

import sys
from pathlib import Path

from rtm_repair_memodayselectgain_qtrain import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), training=False)
