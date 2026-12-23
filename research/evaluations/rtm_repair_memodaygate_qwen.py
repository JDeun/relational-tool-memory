"""R9226. Evaluate the preregistered gate on unseen orchestra and inn rules."""

import sys
from pathlib import Path

from rtm_repair_memodaygate_train import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), training=False)
