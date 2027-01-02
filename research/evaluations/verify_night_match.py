"""Validate the selected pairs without consulting their outcomes for selection."""

import json
from collections import Counter
from pathlib import Path

BASE = Path("research/results/rtm-night-495")


def main():
    raw = json.loads((BASE / "matched.json").read_bytes())["data"]
    scores = json.loads((BASE / "summary.json").read_bytes())
    table = {}
    for idx, key in enumerate("abcdef"):
        cc = raw[key]["counts"]
        if idx < 2:
            for choice in ("0", "1"):
                for change, name in enumerate(("same", "changed")):
                    totals = scores[key]["metrics"][f"{name}-{choice}"]["inside"]
                    assert totals["valid"] == cc[f"{choice}-{change}"]
                    assert totals["fails"] == cc[f"{choice}-{change}-fail"]
        stats = {bit: Counter() for bit in (0, 1)}
        seen = set()
        for identity, bit, rows, match in raw[key]["records"]:
            assert (identity, bit) not in seen
            seen.add((identity, bit))
            assert all(int(r[1][:2], 16) // 16 == idx for r in rows)
            assert [r[:3] for r in rows] == sorted(r[:3] for r in rows)
            allowed = []
            for i, x in enumerate(rows):
                if x[3]:
                    continue
                for j, y in enumerate(rows):
                    if not y[3]:
                        continue
                    diff = abs(x[0] - y[0])
                    if diff <= 28 * 86400:
                        allowed.append((diff, i, j))
            assert match == (list(min(allowed)[1:]) if allowed else [])
            stats[bit]["available"] += 1
            if match:
                a, b = [rows[t][-1] for t in match]
                stats[bit].update(
                    pairs=1,
                    same_failed=a,
                    changed_failed=b,
                    same_only=int(a > b),
                    changed_only=int(a < b),
                )
        table[key] = {"paired": stats, "observed": cc}
    new = [table[k]["paired"][1] for k in "cdef"]
    passed = all(
        x["pairs"] >= 20 and x["same_failed"] > x["changed_failed"] for x in new
    )
    merged = Counter()
    for x in new:
        merged.update(x)
    print(
        json.dumps(
            {"cohorts": table, "new_prior_fail": merged, "direction_gate": passed},
            indent=1,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
