"""R9209. Evaluate the preregistered span reader on unseen museum and studio rules."""

import sys
from pathlib import Path

from rtm_repair_memodayspan_train import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), training=False)
