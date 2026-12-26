"""R9195. New source pairs, independently separated requests and restoration checks."""

import sys
from pathlib import Path

from rtm_repair_memodaylater_train import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), training=False)
