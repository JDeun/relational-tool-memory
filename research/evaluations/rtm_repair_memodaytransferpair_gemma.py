"""R9325. Gemma 4 E2B on the identical fresh bilingual questions."""

import sys
from pathlib import Path

from rtm_repair_memodaytransferpair_qwen import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True)
