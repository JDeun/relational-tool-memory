"""R9706. Measure the frozen Qwen writers."""

import sys
from pathlib import Path

from rtm_repair_memodaymatchedfit_qtrain import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), training=False)
