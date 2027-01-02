"""R9543. Capture physical Gemma responses to both reports."""

import sys
from pathlib import Path

from rtm_repair_memodaywordshift_qwen import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), gemma=True)
