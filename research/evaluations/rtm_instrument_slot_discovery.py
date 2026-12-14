"""Select an unlabelled relation axis from independently controlled tool results."""

from contextlib import closing
from itertools import combinations, product
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

from jsonschema import Draft202012Validator

from rtm_schema_relation_projection import http_tool, mcp_tool, serve_mcp


PROFILES = {"zone-a": (0, 0), "zone-b": (0, 1), "zone-c": (1, 0), "zone-d": (1, 1)}


def validate(database, row):
    with closing(sqlite3.connect(database)) as db:
        a, b = db.execute("SELECT strict, theme FROM profile WHERE name=?", (row["profile"],)).fetchone()
    active = (a, b, a ^ b)[row["kind"]]
    return int(active and row["bad"] and not row["override"])


def http_result(database, row):
    cap = 1 if validate(database, row) else 3
    return {"rejected": int(not Draft202012Validator({"maxItems": cap}).is_valid([1, 1]))}


def mcp_result(database, row):
    cap = 1 if validate(database, row) else 3
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE quota(items INTEGER, cap INTEGER, CHECK(items <= cap))")
        try:
            db.execute("INSERT INTO quota VALUES (2, ?)", (cap,))
        except sqlite3.IntegrityError as error:
            assert "items <= cap" in str(error)
            return {"rejected": 1}
    return {"rejected": 0}


def witness_axes(rows, channels):
    if not rows or any(row["measured"].keys() != channels for row in rows):
        return ()
    candidates = set()
    for left, right in combinations(rows, 2):
        if (left["known"] != right["known"] or left["result"] == right["result"]
                or left["source"] == right["source"] or not (left["intervention"] or right["intervention"])):
            continue
        changed = {channel for channel in channels if left["measured"][channel] != right["measured"][channel]}
        if len(changed) == 1:
            candidates.update(changed)
    return tuple(sorted(candidates))


def choose(rows, channels, maximum_roles=1):
    eligible = witness_axes(rows, channels)
    if not eligible or len(eligible) > maximum_roles:
        return None
    return eligible if maximum_roles > 1 else eligible[0]


def trial(transport, *, mode, relabel, target_axis, maximum_roles=1):
    _, execute, acquire, nesting = transport
    channels = {"sensor-1": "policy", "sensor-2": "layout"}
    if relabel:
        channels = dict(zip(channels, reversed(tuple(channels.values())), strict=True))
    channel_ids = set(channels)
    measured = {channel: acquire(name) for channel, name in channels.items()}
    profiles = [name for name, axes in PROFILES.items() if mode != "correlated" or axes[0] == axes[1]]
    target = 2 if mode == "mixed" else target_axis

    def physical(profile, override):
        body = {"profile": profile, "kind": target, "bad": 1, "override": override, "batch": 0}
        return execute({"batch": body} if nesting else body)

    rows = [{"known": (1, 1), "measured": {}, "result": physical(profile, 1), "source": f"seed-{profile}",
             "intervention": False} for profile in profiles]
    assert choose(rows, channel_ids) is None
    for profile, row in zip(profiles, rows, strict=True):
        row["measured"] = {channel: values[profile] for channel, values in measured.items()}
    assert choose(rows, channel_ids) is None
    rows.extend({"known": (1, 0), "measured": {channel: values[profile] for channel, values in measured.items()},
                 "result": physical(profile, 0), "source": f"controlled-{profile}", "intervention": True}
                for profile in profiles)
    selected = choose(rows, channel_ids, maximum_roles)
    expected = None
    if mode == "orthogonal":
        axis = next(name for name, real in channels.items() if real == ("policy", "layout")[target])
        expected = (axis,) if maximum_roles > 1 else axis
    elif mode == "mixed" and maximum_roles > 1:
        expected = tuple(sorted(channel_ids))
    assert selected == expected, (mode, relabel, expected, selected)
    assert choose([{**row, "source": "one source"} for row in rows], channel_ids, maximum_roles) is None
    removed = [{**row, "measured": {"sensor-1": row["measured"]["sensor-1"]}} for row in rows]
    assert choose(removed, channel_ids, maximum_roles) is None
    restored = json.loads(json.dumps(rows))
    assert choose(restored, channel_ids, maximum_roles) == selected
    return {"mode": mode, "relabel": relabel, "targetAxis": target_axis, "selected": selected, "expected": expected,
            "interventions": len(profiles), "measurements": len(channels)}


def main():
    with TemporaryDirectory(prefix="rtm-instrument-356-") as folder:
        database = Path(folder) / "profiles.sqlite3"
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("CREATE TABLE profile(name TEXT PRIMARY KEY, strict INTEGER, theme INTEGER)")
            db.executemany("INSERT INTO profile VALUES (?, ?, ?)", [(name, *values) for name, values in PROFILES.items()])
        with http_tool(database, preview=http_result) as http, mcp_tool(database, entrypoint=__file__) as mcp:
            rows = {protocol: [trial(tool, mode=mode, relabel=relabel, target_axis=axis)
                               for mode, relabel in product(("orthogonal", "correlated", "mixed"), (False, True))
                               for axis in ((0,) if mode == "mixed" else (0, 1))]
                    for protocol, tool in (("openapi", http), ("mcp", mcp))}
    print(json.dumps({"run": 356, "decision": "keep", "transports": rows,
                      "actualInterventions": sum(row["interventions"] for values in rows.values() for row in values),
                      "approvedCustomerCases": 0}, indent=2))


if __name__ == "__main__":
    if "--stdio" in sys.argv:
        serve_mcp(Path(sys.argv[2]), execute=mcp_result)
    else:
        main()
