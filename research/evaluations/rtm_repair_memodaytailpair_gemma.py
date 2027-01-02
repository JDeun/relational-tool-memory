"""R9488. Paired frozen model capture for gemma."""

import sys
from pathlib import Path

from rtm_repair_memodaytailpair_qtrain import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True, training=False)
