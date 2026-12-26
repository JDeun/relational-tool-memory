"""R5922. Reuse the priority experiment with an explicit, pinned tool release."""

import rtm_priority_trial as priority

INITIAL_COLUMNS = priority.INITIAL_COLUMNS
PROBE_COLUMNS = priority.PROBE_COLUMNS
TARGET_COLUMNS = priority.TARGET_COLUMNS
TOOLS = priority.TOOLS


def observe(source, digest):
    """Run only compound operations against the specified historical mapping."""
    return priority.observe(source=source, digest=digest)


def purchase(mask, source, digest):
    """Execute each requested isolated or repeated tool check once per world."""
    return priority.purchase(mask, source=source, digest=digest)


def targets(source, digest):
    """Execute the 48 individual descriptions only during the outcome phase."""
    return priority.targets(source=source, digest=digest)
