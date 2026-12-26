"""R9270. Matched ferry and theater prompts after fitting all five readouts."""

import sys
from pathlib import Path

from rtm_repair_memodayfocuspair_train import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), training=False)
