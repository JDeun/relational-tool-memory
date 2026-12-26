"""R7158. Reconstruct the new writes, choices and adoption checks."""

import rtm_repair_blindpair_score as score
import rtm_repair_followon_verify as frozen

src, io, PINS = score.src, score.io, score.PINS
DEST = src.file(7158, "verify")


def report():
    return {
        "run": 7158,
        "registration": src.REG,
        "sources": [PINS[n] for n in range(7153, 7158)],
        "layout": "R7146 audit on both new model captures. Read and write errors, restoration tests and all decision counts.",
    }, frozen.replay(src, 7153, score.p.DEST, score.DEST)


if __name__ == "__main__":
    io.save(DEST, *report())
