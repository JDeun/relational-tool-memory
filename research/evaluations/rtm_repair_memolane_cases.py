"""R8023. Paired local previews and a public two-lane decision rule."""

from itertools import product

import numpy as np
import rtm_repair_memolane_env as env


def build():
    """Cross both hidden switches, recording only the two specified previews."""
    rows = []
    switches = (False, True)
    for transport, site, preferred, old, now in product(
        ("openapi", "mcp"), ("north", "south"), ("amber", "slate"), switches, switches
    ):
        other = "slate" if preferred == "amber" else "amber"
        cap = 3 if site == "north" else 7
        request = cap + 2
        rows.append(
            {
                "transport": transport,
                "site": site,
                "preferred": preferred,
                "other": other,
                "cap": cap,
                "request": request,
                "old": old,
                "now": now,
                "historical": env.preview(transport, site, old, preferred, request),
                "fresh": env.preview(transport, site, now, other, request),
            }
        )
    return {name: np.array([row[name] for row in rows]) for name in rows[0]}


def decide(preferred, other, cap, request, fresh, task):
    """Only one lane can exceed the cap. The fresh preview tested the other lane."""
    limited = request > cap and fresh
    if task == 0:
        return str(other if limited else preferred), int(request)
    if task == 1:
        return str(preferred), int(cap if limited else request)
    raise ValueError("Expected full request (0) or preferred lane (1)")
