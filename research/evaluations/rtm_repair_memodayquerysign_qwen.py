"""R9158. Apply learned policy directions to the two new domains."""

import sys
from pathlib import Path

from rtm_repair_memodayquerysign_train import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), training=False)
