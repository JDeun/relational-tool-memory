"""R5865. Use just two old development tools for the cache implementation audit."""

import numpy as np
import rtm_identifier_data as original

io = original.io
REG = "595d2af9cd5203d013a9e1c2f9e103cf9436162b"
DEST = io.ROOT / "rtm-autoresearch-5865-prefix-text.json"


def report():
    old = io.load(original.old.DEST, original.ORIGINAL)
    tools = [0, 15]
    messages = old["messages"][tools]
    notes = old["notes"][tools].reshape(2, 4)
    prefix = np.array(
        [
            [f"Stored codes:\nA = {a}\nB = {b}\n" for a, b in (m, m[::-1])]
            for m in messages
        ]
    )
    query = np.array([[original.query(s) for s in row] for row in notes])
    for i, d, j in np.ndindex(2, 2, 4):
        assert prefix[i, d] + query[i, j] == original.table(
            notes[i, j], *messages[i, :: 1 - 2 * d]
        )
    return {
        "registration": REG,
        "run": 5865,
        "source": original.ORIGINAL,
        "development": ["json", "zlib"],
    }, {"prefix": prefix, "query": query}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
