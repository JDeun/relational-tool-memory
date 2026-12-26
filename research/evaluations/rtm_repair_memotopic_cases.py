"""R8086. Match two service descriptions to a request and real R436 receipts."""

from functools import cache
from itertools import product

import numpy as np
from rtm_repair_memoquotaact_cases import LANES, _best, accepts

TRANSPORTS = ("openapi", "mcp")


def _grid(transport, site, preferred, mode):
    args = transport, site, preferred, mode
    other = LANES[1 - LANES.index(preferred)]
    current = accepts(*args, other, 8)
    probe = accepts(*args, preferred, 6)
    # Keep the exhaustive permissions and utility maximizer out of the public keys.
    allowed = np.array(
        [[accepts(*args, lane, q) for q in range(1, 9)] for lane in LANES]
    )
    return current, probe, allowed, _best(allowed, preferred)


def build(seed=808601, *, pairs=None):
    """Cross task, card order and query within each provider, keeping audits fixed."""
    if pairs is None:
        from rtm_repair_memotopic_text import NORTH, SOUTH

        pairs = NORTH, SOUTH
    rng = np.random.default_rng(seed)
    factors = np.array(list(product((0, 1), repeat=4)))
    grid = cache(_grid)
    rows = []
    for site, providers in zip(("north", "south"), pairs, strict=True):
        if len(providers) != 32:
            raise ValueError("Expected 32 providers per site")
        for offset, language in ((0, "en"), (16, "ko")):
            # Each language at each site has all 16 combinations exactly once.
            for j, axes in enumerate(rng.permutation(factors), offset):
                pref, t, obvious, flag = map(int, axes)
                preferred, transport = LANES[pref], TRANSPORTS[t]
                descriptions, questions = zip(*providers[j], strict=True)
                if (
                    len(set(descriptions)) != 2
                    or len(set(questions)) != 2
                    or len(descriptions) != 2
                ):
                    raise ValueError(
                        "Expected two distinct service descriptions and questions"
                    )
                args = transport, site, preferred
                old, a, b = map(int, rng.integers(2, size=3))
                past = accepts(*args, 2 + old, preferred, 7)
                audits = []
                for service, previous in enumerate((a, b)):
                    actual = previous ^ flag ^ service
                    audits.append(
                        (
                            accepts(*args, 2 + previous, preferred, 7),
                            accepts(*args, 2 + actual, preferred, 7),
                        )
                    )
                group = len(rows) // 8
                for task, order, query in product((0, 1), repeat=3):
                    mode = 2 + (old ^ flag ^ query) if task else obvious
                    current, probe, allowed, target = grid(*args, mode)
                    keys = (
                        past,
                        current,
                        probe,
                        pref,
                        *audits[order],
                        *audits[1 - order],
                    )
                    rows.append(
                        {
                            "site": site,
                            "transport": transport,
                            "preferred": preferred,
                            "group": group,
                            "language": language,
                            "cards": (descriptions[order], descriptions[1 - order]),
                            "query": questions[query],
                            "keys": keys,
                            "match": order ^ query,
                            "mode": mode,
                            "target": target,
                            "allowed": allowed,
                        }
                    )
    return {key: np.asarray([r[key] for r in rows]) for key in rows[0]}
