"""R6152. Execute the frozen decisions and only the additional checks they request."""

import rtm_repair_bridge_execute as execute
import rtm_repair_bridge_policy as policy

io = policy.io
PINS = policy.PINS
data = policy.data
DEST = data.file(6152, "bridge-actions")


def report():
    a = io.load(data.DEST, PINS[6148])
    p = io.load(policy.DEST, PINS[6151])
    return {
        "run": 6152,
        "registration": data.REG,
        "sources": [PINS[6148], PINS[6151]],
        "arms": policy.ARMS,
        "layout": "Decision axes then actual first-field fault and purchased report flip (false,true). Seen 0 and probeIndex -1 indicate no purchase. Probe receipt is before report noise.",
    }, execute.execute(a["pair"][data.N :] - 3, p["first"], p["buy"])


if __name__ == "__main__":
    io.save(DEST, *report())
