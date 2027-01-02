"""R9391. Capture held-out states on Gemma."""

import sys
from pathlib import Path

from rtm_repair_memodaymixfit_trainq import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True, training=False)
