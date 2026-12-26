"""R7016. Apply the R7009 criteria without any threshold search."""

import rtm_repair_rolepanel_policy as policy
import rtm_repair_roletrust_score as dev

src = policy.src
io, PINS = src.io, src.PINS
LOCK = "0d06162b0c8ff4ceea62c4ff3a5ba6ac717c18544c9018b91047496a40651948"
COMMIT = "d8dfd1fb69dff5cc35256d73cacd17f43cc963d5"
DEST = src.file(7016, "score")


def report():
    if PINS[7015] != LOCK:
        raise ValueError("Changed independent forecasts")
    data = io.load(src.DEST, PINS[7012])
    p = io.load(policy.DEST, LOCK)
    out = dev.evaluate(data, p, src.keys())
    return dev.metadata(7016, src.REG, (7012, 7015), LOCK, COMMIT), out


if __name__ == "__main__":
    io.save(DEST, *report())
