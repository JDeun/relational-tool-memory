"""R9563. Matched frozen Gemma component ablation."""

import sys
from pathlib import Path

from rtm_repair_memodayweakwrite_qwen import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True)
