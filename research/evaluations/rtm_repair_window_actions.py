"""R6165. Exercise each distinct terminal decision without giving it future receipts."""

import rtm_repair_window_execute as runner
import rtm_repair_window_policy as policy

io = policy.io
data = policy.data
PINS = policy.PINS
DEST = data.file(6165, "window-actions")


def report():
    p = io.load(policy.DEST, PINS[6164])
    return {
        "run": 6165,
        "registration": policy.REG,
        "source": PINS[6164],
        "layout": "Execute each reader and binary override once for each case, true first-field fault, and verifier flip. Histories producing identical decisions reuse this conditional table. Unpurchased report 0, receipt -1. All purchased checks are real interventions followed by simulated report noise.",
    }, runner.execute(p["pair"], p["first"], p["buy"])


if __name__ == "__main__":
    io.save(DEST, *report())
