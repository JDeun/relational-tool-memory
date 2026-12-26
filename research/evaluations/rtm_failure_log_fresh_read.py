"""R5822/23. Apply the unchanged R5809/10 reader to a new, locked set of native errors."""

import argparse
from pathlib import Path
from unittest.mock import patch

import rtm_failure_log_read as read

INPUT = "47b4e5dd96607189ac27abebe7e84c04edf7c681d395d7211bf6e965be2c9739"
REG = "2dda86f90202cdc7e46df4c9687b434aafdc4213"
RUN = {"qwen": 5822, "gemma": 5823}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUN)
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    with patch.multiple(read, INPUT=INPUT, REG=REG, RUN=RUN):
        read.run(**vars(parser.parse_args()))
