"""R5888/89. Run only blinded strings and fixed, per-display coefficients."""

import sys
from pathlib import Path

import rtm_retrieval_writer as writer

SOURCE = "c609956b2f4dcfa92fccd97d5ff304d26469083d4b8365cb208b9f2d230cd49d"
REG = "f950fa2d065ed801b65e44961cb8646c6f925b22"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    _, name, model, data, out = sys.argv
    n = {"qwen": 5888, "gemma": 5889}[name]
    writer.middle.run.run(
        name,
        Path(model),
        Path(data),
        Path(out),
        kind="attention",
        func=writer.attend,
        registered=(n, REG),
        source=SOURCE,
    )
