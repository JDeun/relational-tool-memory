"""R9592. Measure the frozen gemma control or test states."""

import sys
from pathlib import Path

from rtm_repair_memodayselectgain_qtrain import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True, training=False)
