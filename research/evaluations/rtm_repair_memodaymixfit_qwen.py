"""R9390. Capture held-out states on Qwen."""

import sys
from pathlib import Path

from rtm_repair_memodaymixfit_trainq import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=False, training=False)
