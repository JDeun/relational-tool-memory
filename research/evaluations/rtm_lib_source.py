"""Read a pinned subset of General. Only numeric release order is reconstructed."""

import hashlib
import itertools
import json
import re
import sys
from pathlib import Path
from uuid import UUID

import tomllib
from rtm_lib_audit import audit

ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-library-510"
SET = json.loads((ROOT / "cohorts.json").read_text())


def files():
    for group in SET["groups"].values():
        for name in group:
            if not re.fullmatch("[A-Z][a-zA-Z0-9_]*", name):
                raise ValueError("invalid project")
            for item in ("Versions", "Deps"):
                yield f"{name[0]}/{name}/{item}.toml"


def manifest(root):
    d = Path(root).resolve(strict=True)
    info = {}
    for key in files():
        p = d / key
        if not p.is_file():
            info[key] = None
            continue
        if p.is_symlink() or p.resolve() != p or p.stat().st_size > 131072:
            raise ValueError("invalid file")
        data = p.read_bytes()
        info[key] = [len(data), hashlib.sha256(data).hexdigest()]
    return {"files": info, "revision": SET["revision"]}


def prefix(s):
    token = s.strip()
    if token == "*":
        return ()
    parts = token.removeprefix("v").split(".")
    if not 1 <= len(parts) <= 3 or any(
        not re.fullmatch("[0-9]+", x) or int(x) >= 2**32 for x in parts
    ):
        raise ValueError("unsupported bound")
    return tuple(map(int, parts))


def span(key):
    left, *right = key.split("-")
    if len(right) > 1:
        raise ValueError("range")
    a, b = prefix(left), prefix(right[0] if right else left)
    if a[: len(b)] > b and b[: len(a)] < a:
        raise ValueError("empty")
    return a, b


def decode(v, d):
    versions = tomllib.loads(v.decode())
    blocks = tomllib.loads(d.decode())
    declarations = []
    targets = {}
    for k, entries in blocks.items():
        bounds = span(k)
        bucket = {}
        for name, token in entries.items():
            uid = str(UUID(token))
            if uid != token.lower():
                raise ValueError("UUID")
            if name != "julia":
                targets.setdefault(name, set()).add(uid)
            bucket[name] = uid
        declarations.append((bounds, bucket))
    cleaned = {}
    omitted = {"withdrawn": 0, "nonstandard": 0}
    for name, meta in versions.items():
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", name) or any(
            x != str(int(x)) for x in name.split(".")
        ):
            omitted["nonstandard"] += 1
            continue
        if type(meta.get("yanked", False)) is not bool:
            raise ValueError("yanked")
        if meta.get("yanked", False):
            omitted["withdrawn"] += 1
            continue
        n = prefix(name)
        mapping = {}
        for (a, b), items in declarations:
            if n[: len(a)] >= a and n[: len(b)] <= b:
                if mapping.keys() & items.keys():
                    raise ValueError("overlap")
                mapping.update(items)
        mapping.pop("julia", None)
        cleaned[n] = tuple(sorted(set(mapping.values())))
    if cleaned != audit(v, d):
        raise ArithmeticError("disagreement between parsers")
    return cleaned, omitted, targets


def projects(root):
    info = manifest(root)
    if info != json.loads((ROOT / "manifest.json").read_bytes()):
        raise ValueError("changed source")
    groups = {}
    stats = {}
    for g, names in SET["groups"].items():
        timelines = {}
        reasons = {}
        skipped = {"withdrawn": 0, "nonstandard": 0}
        references = set()
        for name in names:
            paths = [
                Path(root) / name[0] / name / (s + ".toml")
                for s in ("Versions", "Deps")
            ]
            if not all(p.is_file() for p in paths):
                reasons[name] = "missing"
                continue
            try:
                history, counts, targets = decode(*(p.read_bytes() for p in paths))
            except (TypeError, AttributeError, ValueError) as e:
                reasons[name] = type(e).__name__
                continue
            if len(history) < 2:
                reasons[name] = "short"
                continue
            for k, c in counts.items():
                skipped[k] += c
            references.update(targets)
            timelines[name] = [frozenset(history[u]) for u in sorted(history)]
        stats[g] = {"skipped": skipped, "excluded": reasons, "refs": references}
        groups[g] = timelines
    return groups, stats


def vocabulary(timelines):
    return set().union(*(s for series in timelines.values() for s in series))


def describe(timelines, known):
    out = {
        "projects": len(timelines),
        "releases": 0,
        "transitions": 0,
        "identical": 0,
        "retained": 0,
        "new": 0,
        "known_new": 0,
        "returned": 0,
        "lost": 0,
        "new_events": 0,
        "known_events": 0,
        "pairs": 0,
        "multiple": 0,
        "novel_targets": len(vocabulary(timelines) - known),
    }
    for series in timelines.values():
        out["releases"] += len(series)
        out["transitions"] += len(series) - 1
        past = set(series[0])
        good, any_new = 0, 0
        for a, b in itertools.pairwise(series):
            fresh = b - past
            out["identical"] += int(a == b)
            out["retained"] += len(a & b)
            out["new"] += len(fresh)
            out["known_new"] += len(fresh & known)
            out["returned"] += len((b - a) & past)
            out["lost"] += len(a - b)
            good += bool(fresh & known)
            any_new += bool(fresh)
            past.update(b)
        out["new_events"] += any_new
        out["known_events"] += good
        out["pairs"] += int(good >= 2)
        out["multiple"] += int(any_new >= 2)
    return out


def report(root):
    groups, stats = projects(root)
    out = {}
    for key, timelines in groups.items():
        train = groups["train" + key[-1]]
        vocab = vocabulary(train)
        if key.startswith("train"):
            # Training coverage is measured without the query project.
            rows = []
            for name, h in timelines.items():
                other = {k: v for k, v in timelines.items() if k != name}
                rows.append(describe({name: h}, vocabulary(other)))
            data = {k: sum(x[k] for x in rows) for k in rows[0]}
        else:
            data = describe(timelines, vocab)
        refs = stats[key].pop("refs")
        data.update(
            stats[key],
            train_vocab=len(vocab),
            targets=len(vocabulary(timelines)),
            other_test_names=len(refs & set(SET["groups"]["test" + key[-1]])),
        )
        out[key] = data
    return out


if __name__ == "__main__":
    f = {"manifest": manifest, "report": report}[sys.argv[1]]
    print(json.dumps(f(sys.argv[2]), indent=2, sort_keys=True))
