"""R9707. Measure the frozen Gemma writers."""

import sys
from pathlib import Path

from rtm_repair_memodaymatchedfit_qtrain import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True, training=False)
