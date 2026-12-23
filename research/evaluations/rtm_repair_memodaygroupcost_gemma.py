"""R9349. Run the same competing-explanation reader on Gemma 4 E2B."""

import sys
from pathlib import Path

from rtm_repair_memodaygroupcost_qwen import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True)
