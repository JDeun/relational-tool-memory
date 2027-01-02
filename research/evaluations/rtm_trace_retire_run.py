"""R6047/48. Fit with outages and replay the original policy on every new query."""

import sys
from pathlib import Path

import rtm_trace_run as base

if __name__ == "__main__":
    base.run(
        sys.argv[1],
        *(Path(a) for a in sys.argv[2:]),
        start=6047,
        label="retire",
        source="fdf8be1aead40a22d2d134536a6d5ae479870ed16198b001cc2d3274b0d532ad",
        registration="6d0f7132ad199f805e9db4d65cf8745c8a1512b3",
        replay_prior=True,
    )
