"""GINGER. Apply frozen choices and read only the replies they request."""

import json
import sys
from itertools import product
from pathlib import Path

HISTORY = {h: i for i, h in enumerate(product((-1, 1), repeat=5))}


def predict(policies, history, reveal):
    """Fix all actions before revealing one sign per distinct requested action."""
    index = HISTORY[tuple(history)]
    rows = {name: table[index] for name, table in policies.items()}
    actions = {name: row[0] for name, row in rows.items()}
    requested = set(actions.values()) - {0}
    if not requested.issubset(range(1, 7)):
        raise ValueError("invalid action")
    signs = {action: reveal(action) for action in sorted(requested)}
    if any(v not in (-1, 1) for v in signs.values()):
        raise ValueError("invalid response")
    out = {}
    for name, action in actions.items():
        # Column 1 holds the forced action. Only the adaptive policy is tested.
        col = 2 if not action else 3 + 2 * (action - 1) + (signs[action] == 1)
        out[name] = [action, rows[name][col]]
    return out


def apply(tables, blocks):
    frozen = {(t["device"], t["q"]): t["policies"] for t in tables}
    if len(frozen) != len(tables):
        raise ValueError("duplicate policy condition")
    records = []
    for block in blocks:
        device, q = block["device"], block["q"]
        policies = frozen.pop((device, q))
        predictions = {name: [] for name in policies}
        for i, h in enumerate(block["histories"]):

            def reveal(action, source=block, row=i):
                return source["replies"][row][action - 1]

            for name, pair in predict(policies, h, reveal).items():
                predictions[name].append(pair)
        records.append({"device": device, "q": q, "predictions": predictions})
    if frozen:
        raise ValueError("missing test condition")
    return records


if __name__ == "__main__":
    policies = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    events = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    print(json.dumps(apply(policies, events), sort_keys=True))
