"""R5916/17. Only the size of the fixed direction write changes."""

import sys
from functools import partial
from pathlib import Path

import rtm_direction_run as original

REG = "09d7a5abdca35a2a355aca15edaff11a974cb0e9"
SCALE = 0.20

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    _, name, model, data, out = sys.argv
    n = {"qwen": 5916, "gemma": 5917}[name]
    original.middle.run.run(
        name,
        Path(model),
        Path(data),
        Path(out),
        kind="attention",
        func=partial(original.attend, scale=SCALE),
        registered=(n, REG),
        source=original.SOURCE,
    )
