"""Audit keyed estimates independently of row, trial or sample iteration order."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"
FILES = {
    "3776-two-rates-score": 48,
    "3808-fallback-score": 60,
    "3856-direction-reader-score": 48,
    "3904-correction-score": 48,
    "3944-centered-score": 60,
    "4004-both-writes": 72,
    "4020-confirm-sign": 144,
    "3960-centered-port": 144,
    "4052-learn-sign": 84,
}


def audit(name, count):
    path = ROOT / f"rtm-autoresearch-{name}.json"
    d = json.loads(path.read_text())
    assert d["run"] == int(name[:4]) and len(d["contrasts"]) == count
    names = d["names"]
    assert len(set(names)) == len(names)
    seen = {}
    errors = []
    for key, entry in d["contrasts"].items():
        if "families" in d:
            family, rest = key.split("/", 1)
            tag, method = rest.rsplit("/", 1)
            row = d["families"][family]["rows"][tag]
        else:
            simple = key
            table = d
            if "models" in d:
                family, simple = key.split("/", 1)
                table = d["models"][family]
            trial, env, schedule, method = simple.split("/")
            row = table["trials"][trial]["rows"][f"{env}/{schedule}/all"]
        group = key.rsplit("/", 1)[0]
        seen.setdefault(group, set()).add(method)
        point = entry.get("mean", entry.get("point"))
        errors.append(abs(point - (row[0] - row[names.index(method)])))
        if entry["lower"] is not None:
            assert entry["se"] > 0 and d["critical"] > 0
            assert abs(point - entry["se"] * d["critical"] - entry["lower"]) < 2e-15
    assert len(seen) == 12 * len(d.get("models", d.get("families", {"default": 1})))
    assert all(v == next(iter(seen.values())) for v in seen.values())
    return errors


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", type=int)
    args = p.parse_args()
    unknown = set(args.runs) - {int(key[:4]) for key in FILES}
    if unknown:
        p.error(f"unregistered results {sorted(unknown)}")
    for name, n in FILES.items():
        if not args.runs or int(name[:4]) in args.runs:
            errors = audit(name, n)
            print(name, n, max(errors))
            assert max(errors) < 2e-15
    failed = audit("4020-invalid-order", 144)
    assert sum(e > 2e-15 for e in failed) == 72
    print("negative control: 72 mismatches")
