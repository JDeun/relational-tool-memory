"""R9312. Capture the Gemma ferry and theatre states after pinning the readers."""

import sys
from pathlib import Path

from rtm_repair_memodayfocusgem_train import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), training=False)
