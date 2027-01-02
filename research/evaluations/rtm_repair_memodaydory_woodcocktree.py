"""Scalar multiplication ledger for the core recurrence only."""

import json


def costs(n, h):
    base = 4 * 54 * (n + 1)
    rest = (4 - h) * 54 * (n + 1)
    return {
        "steps": n,
        "heads": h,
        "native": base,
        "soft": rest + h * n * 6,
        "hard": rest,
        "contract_all": rest + h * n * 6,
        "contract_one": rest + h * n * 2,
        "parallel": base + h * n * 6,
        "backup": h * 6,
        "tool_state": h * 6,
        "weights": 3 * n,
    }


if __name__ == "__main__":
    print(json.dumps([costs(n, h) for n in (4, 8, 16) for h in (1, 2)], sort_keys=True))
