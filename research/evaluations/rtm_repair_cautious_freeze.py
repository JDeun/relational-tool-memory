"""R6779. Store all seven signed actions and the five gate masks before grading."""

import rtm_repair_cautious_policy as policy
import rtm_repair_gatehold_freeze as previous

data, io, PINS, REG = policy.data, policy.io, policy.PINS, policy.REG
DEST = data.file(6779, "freeze")


def report():
    return previous.seal(data, policy, 6773)


if __name__ == "__main__":
    io.save(DEST, *report())
