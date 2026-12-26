"""R6074/75. Obtain both frozen internal forecasts before external revalidation."""

import sys
from pathlib import Path

import rtm_trace_return_run as prior

SOURCE = "2690c042cf532bbc9d9d20bfa7c9cde6cc32d6787fec4539d720c77aa3259366"
REG = "9124d10ba66633dbaca1cce59849029f9b3febad"

if __name__ == "__main__":
    prior.execute(
        sys.argv[1],
        *(Path(p) for p in sys.argv[2:]),
        first=6074,
        label="recheck",
        source=SOURCE,
        registration=REG,
    )
