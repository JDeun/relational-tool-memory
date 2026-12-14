"""Check symmetric learned slots and physical evidence for two unknown roles."""

from contextlib import closing
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

from rtm_instrument_slot_discovery import PROFILES, http_result, mcp_result, trial
from rtm_relation_role_training import FAMILIES
from rtm_schema_relation_projection import http_tool, mcp_tool, serve_mcp


EXCHANGE = (0, 2, 1, 3)
PRIORS = {mask: weight for weight, rules in zip((2, 1, 4), FAMILIES.values(), strict=True) for mask in rules}


def moved(mask):
    return sum(((mask >> i) & 1) << other for i, other in enumerate(EXCHANGE))


def posterior(evidence, query):
    active = {mask: weight for mask, weight in PRIORS.items()
              if all(value is None or (mask >> point) & 1 == value for point, value in enumerate(evidence))}
    if not active:
        return None
    return Fraction(sum(weight for mask, weight in active.items() if (mask >> query) & 1), sum(active.values()))


def verify_exchange():
    for family in FAMILIES.values():
        assert set(map(moved, family)) == set(family)
    checks = 0
    for evidence in product((None, 0, 1), repeat=4):
        renamed = tuple(evidence[position] for position in EXCHANGE)
        for original, replacement in enumerate(EXCHANGE):
            assert posterior(evidence, original) == posterior(renamed, replacement)
            checks += 1
    return checks


def main():
    exhaustive = verify_exchange()
    with TemporaryDirectory(prefix="rtm-instrument-360-") as folder:
        database = Path(folder) / "fixture.sqlite3"
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("CREATE TABLE profile(name TEXT PRIMARY KEY, strict INTEGER, theme INTEGER)")
            db.executemany("INSERT INTO profile VALUES (?, ?, ?)", [(name, *levels) for name, levels in PROFILES.items()])
        with http_tool(database, preview=http_result) as http, mcp_tool(database, entrypoint=__file__) as mcp:
            rows = {protocol: [trial(tool, mode=mode, relabel=relabel, target_axis=axis, maximum_roles=2)
                               for mode, relabel in product(("orthogonal", "correlated", "mixed"), (False, True))
                               for axis in ((0,) if mode == "mixed" else (0, 1))]
                    for protocol, tool in (("openapi", http), ("mcp", mcp))}
    cost = sum(row["interventions"] for cases in rows.values() for row in cases)
    print(json.dumps({"run": 360, "decision": "keep", "exactPermutationCases": exhaustive, "rows": rows,
                      "actualInterventions": cost, "approvedCustomerCases": 0}, indent=2))


if __name__ == "__main__":
    if "--stdio" in sys.argv:
        serve_mcp(Path(sys.argv[2]), execute=mcp_result)
    else:
        main()
