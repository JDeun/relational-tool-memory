"""R9367. Repeat actual mixed-gate interventions on the frozen Gemma E2B."""

import sys
from pathlib import Path

from rtm_repair_memodayconfidencepair_qwen import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True)
