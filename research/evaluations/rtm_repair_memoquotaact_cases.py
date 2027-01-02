"""R8041. Actual regional receipts with partially observed per-lane limits."""

from itertools import product

import numpy as np

LANES = ("amber", "slate")
LIMITS = (4, 4, 6, 7)


def accepts(transport, site, preferred, mode, lane, amount):
    """Run one native R436 preview. Mode zero caps the nonpreferred lane."""
    from rtm_workflow_payload_transports import (
        REGIONAL_LIMITS,
        RegionalPolicy,
        request_payload,
    )

    if transport not in REGIONAL_LIMITS or site not in REGIONAL_LIMITS[transport]:
        raise ValueError("Unknown transport or site")
    if preferred not in LANES or lane not in LANES:
        raise ValueError("Unknown lane")
    for value in (mode, amount):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError("Expected integer mode and amount")
    if not 0 <= mode < len(LIMITS) or amount < 0:
        raise ValueError("Invalid mode or amount")

    policy = RegionalPolicy(transport)
    # The MCP validator compares against an exclusive bound. The SQLite
    # constraint uses an inclusive bound. Both must admit the last unit.
    bound = LIMITS[mode] + int(transport == "mcp")
    policy.configure(5 + bound - REGIONAL_LIMITS[transport][site], False)
    limited = preferred if mode else LANES[1 - LANES.index(preferred)]
    default = "amber" if transport == "openapi" else "slate"
    if default != limited:
        policy.switch_lanes()
    payload = request_payload(transport, int(amount), lane, site=site)
    return policy.regional_rejection(payload) == 0


def _best(allowed, preferred):
    utility = np.arange(1, 9) - 3 * (np.array(LANES)[:, None] != preferred)
    best = np.argwhere(allowed & (utility == utility[allowed].max()))
    if len(best) != 1:
        raise ValueError("Expected a unique best permitted request")
    lane, index = best[0]
    return lane, index + 1


def build():
    """Keep hidden mode, exhaustive permissions and ideal actions for scoring."""
    rows = []
    for site, transport, preferred, reliability, old, mode in product(
        ("north", "south"), ("openapi", "mcp"), LANES, (0, 1), (0, 1), range(4)
    ):
        other = LANES[1 - LANES.index(preferred)]
        args = transport, site, preferred
        past = accepts(*args, 2 + old, preferred, 7)
        current = accepts(*args, mode, other, 8)
        probe = accepts(*args, mode, preferred, 6)
        allowed = np.array(
            [
                [accepts(*args, mode, lane, amount) for amount in range(1, 9)]
                for lane in LANES
            ]
        )
        rows.append(
            {
                "site": site,
                "transport": transport,
                "preferred": preferred,
                "reliability": reliability,
                "old": old,
                "mode": mode,
                "other": other,
                "past": past,
                "current": current,
                "probe": probe,
                "allowed": allowed,
                "target": _best(allowed, preferred),
            }
        )
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}
