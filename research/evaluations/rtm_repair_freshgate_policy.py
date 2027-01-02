"""R7138. Reapply the eleven frozen policies to fresh queries with learned writes."""

import rtm_repair_freshtrust_policy as current
import rtm_repair_orientuse_policy as old

io, PINS, REG = old.io, old.PINS, old.REG
POLICIES = old.POLICIES
READERS = (*old.READERS, "learned", "off+1s", "off+4s", "off+16s", "off+64s")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-freshgate-{label}.json"


DEST = file(7138, "policy")


def report():
    fixed = io.load(current.DEST, PINS[7135])
    data = io.load(current.src.DEST, PINS[7132])
    alpha = io.load(old.fit.DEST, PINS[7126])["alpha"]
    result = old.choices(data, fixed, alpha, fresh=True)
    return {
        "run": 7138,
        "registration": REG,
        "sources": [PINS[n] for n in (7126, 7132, 7135)],
        "methods": POLICIES,
        "readers": READERS,
        "layout": "R7129 layout with 23 readers. The first uses learned writes. Last five readers use the same learned signal alone or externally added to the disabled-model margins. Live selection retains the original absolute hybrid margin.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
