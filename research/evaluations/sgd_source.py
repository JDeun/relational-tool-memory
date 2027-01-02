"""Pinned SGD/SGD-X material. See docs/sgd-revision.md for attribution."""

import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

BASE = "https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/"
FILES = {
    "dev/dialogues_001.json": [2225937, "d9c9d93494f7a74ae22692c6819e80f8a5244763"],
    "dev/dialogues_002.json": [2507250, "fc199abe65125e63864173ef5b89533b048427bb"],
    "dev/dialogues_003.json": [1965028, "6abbd79ddd2c58c386ca9cfb748bb55a4efd7be5"],
    "dev/dialogues_004.json": [2794855, "81329efc5ef7169f455cd5f1a3a47d1de6fc419b"],
    "dev/schema.json": [45576, "17c2be3f31433521f2c3d14ac0db7f0608a79b28"],
    "sgd_x/data/v5/dev/schema.json": [
        49541,
        "959cc497875d4bcbd0adbbc9429b07e14c0f2945",
    ],
    "sgd_x/data/v5/test/schema.json": [
        60854,
        "f33c572101ccd9895f23e9311258cf6748e6d459",
    ],
    "test/dialogues_001.json": [2039827, "c5dd2b6494e9a1399e73103b8ebb232aec831d07"],
    "test/dialogues_002.json": [1954151, "5b1701632cbd64a991d933488a2284d2290858b3"],
    "test/dialogues_003.json": [1817838, "4642cea9712f9834c5e1375f791baa16a00aa484"],
    "test/dialogues_004.json": [2554643, "bc085333f1e21372e30d98e271bc26711fcb28bf"],
    "test/schema.json": [54864, "6cb0fc131da22b43bb4672ec89755f19e7d278ff"],
    "train/dialogues_001.json": [3128575, "8a6c8c418c4d7f37442831c06064451fb2c5b303"],
    "train/dialogues_002.json": [2233395, "30b2010162fcf053807ce468c5fecc48ee2cf6ea"],
    "train/dialogues_003.json": [1804298, "868886a2a63d467a8e4c59742d6cf956b6a0bd03"],
    "train/dialogues_004.json": [2502125, "ca113a6882c7d5a32f058181285f12822858f948"],
    "train/schema.json": [75764, "4d5f81f28d15fbbd3d792dd14afc8e46cefb6e4b"],
}
SPLITS = ("train", "dev", "test")


def validate(raw, size, blob):
    if (
        len(raw) != size
        or hashlib.sha1(b"blob " + str(size).encode() + b"\0" + raw).hexdigest() != blob
    ):
        raise ValueError("Unexpected source revision")
    return hashlib.sha256(raw).hexdigest()


def read(root, fetch=False):
    bag = {}
    hashes = {}
    for name, (size, blob) in FILES.items():
        path = Path(root) / name
        if fetch and not path.exists():
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            raw = subprocess.check_output(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    "40",
                    BASE + name,
                ]
            )
            validate(raw, size, blob)
            with path.open("xb") as fp:
                fp.write(raw)
        raw = path.read_bytes()
        hashes[name] = validate(raw, size, blob)
        bag[name] = json.loads(raw)
    return bag, hashes


def schemas(bag):
    original = {}
    alt = {}
    for split in SPLITS:
        rows = bag[split + "/schema.json"]
        original[split] = {f["service_name"]: f for f in rows}
        assert len(original[split]) == len(rows)
        if split == "train":
            continue
        variant = bag["sgd_x/data/v5/" + split + "/schema.json"]
        assert len({f["service_name"] for f in variant}) == len(rows) == len(variant)
        alt[split] = {}
        for a, b in zip(rows, variant, strict=True):
            assert a["service_name"] + "5" == b["service_name"]
            for f in (a, b):
                assert len({s["name"] for s in f["slots"]}) == len(f["slots"])
            for x, y in zip(a["slots"], b["slots"], strict=True):
                assert x["is_categorical"] == y["is_categorical"]
                if x["is_categorical"]:
                    assert set(x["possible_values"]) == set(y["possible_values"])
            alt[split][a["service_name"]] = b
    return original, alt


def sources(bag, split):
    return [
        d
        for name, items in bag.items()
        if name.startswith(split + "/dialogues_")
        for d in items
    ]


def clean(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def signature(d):
    utterances = [t["utterance"] for t in d["turns"]]
    u = " ".join(t["utterance"] for t in d["turns"] if t["speaker"] == "USER")
    x = re.sub(r"\W", "", clean(u))
    return clean(" ".join(utterances)), {x[j : j + 5] for j in range(len(x) - 4)}


def duplicate(a, b):
    return a[0] == b[0] or 20 * len(a[1] & b[1]) >= 9 * (len(a[1]) + len(b[1]))


def rank(d, split):
    return hashlib.sha256(
        ("474101001:" + split + ":" + d["dialogue_id"]).encode()
    ).hexdigest()


def sample(bag, original):
    selected = {}
    seen = []
    blocked = set(original["train"])
    stats = {}
    for split in SPLITS:
        candidates = defaultdict(list)
        for d in sources(bag, split):
            if len(d["services"]) != 1:
                continue
            name = d["services"][0]
            if split != "train" and name in blocked:
                continue
            candidates[name].append(d)
        for items in candidates.values():
            items.sort(key=lambda d: rank(d, split), reverse=True)
        keep = []
        skipped = 0
        limit = 32 if split == "train" else 12
        while any(candidates.values()) and len(keep) < limit:
            for service in sorted(candidates):
                items = candidates[service]
                while items:
                    row = items.pop()
                    sig = signature(row)
                    if any(duplicate(sig, s) for s in seen):
                        skipped += 1
                        continue
                    keep.append(row)
                    seen.append(sig)
                    break
                if len(keep) == limit:
                    break
        assert keep
        selected[split] = keep
        counts = Counter(d["services"][0] for d in keep)
        if split != "train":
            blocked.update(counts)
        stats[split] = {
            "available": len(candidates),
            "picked": dict(counts),
            "skipped": skipped,
            "rows": len(keep),
            "digest": hashlib.sha256(
                "".join(rank(d, split) for d in keep).encode()
            ).hexdigest(),
        }
    return selected, stats


@dataclass(frozen=True)
class Field:
    name: str
    description: str
    categorical: bool
    choices: tuple[str, ...]


@dataclass(frozen=True)
class Dialogue:
    turns: tuple[tuple[str, str], ...]
    fields: tuple[Field, ...]


def project(d, spec):
    fields = tuple(
        Field(
            s["name"],
            s["description"],
            s["is_categorical"],
            tuple(s["possible_values"]) if s["is_categorical"] else (),
        )
        for s in spec["slots"]
    )
    return Dialogue(tuple((t["speaker"], t["utterance"]) for t in d["turns"]), fields)


def gold(d, spec):
    service = spec["service_name"]
    assert d["services"] == [service]
    result = []
    for t in d["turns"]:
        if t["speaker"] != "USER":
            continue
        (f,) = t["frames"]
        assert f["service"] == service
        values = f["state"]["slot_values"]
        assert set(values) <= {s["name"] for s in spec["slots"]}
        result.append(
            tuple(
                frozenset(clean(x) for x in values.get(s["name"], []))
                for s in spec["slots"]
            )
        )
    return result


def change(prev, now):
    if not now:
        return "removed" if prev else "inactive"
    if not prev:
        return "new"
    return "kept" if prev & now else "replaced"


def dataset(root, fetch=False):
    bag, hashes = read(root, fetch)
    original, alt = schemas(bag)
    selected, stats = sample(bag, original)
    records = {}
    for split, rows in selected.items():
        entries = []
        counts = Counter()
        for d in rows:
            name = d["services"][0]
            spec = original[split][name]
            public = project(d, spec)
            other = None if split == "train" else project(d, alt[split][name])
            target = gold(d, spec)
            entries.append((public, other, target))
            counts["utterances"] += len(public.turns)
            counts["bytes"] += sum(len(t.encode()) for _, t in public.turns)
            counts["users"] += len(target)
            counts["probes"] += len(target) * len(public.fields)
            prev = [frozenset() for _ in public.fields]
            for states in target:
                counts.update(change(x, y) for x, y in zip(prev, states, strict=True))
                prev = states
        stats[split]["counts"] = dict(counts)
        records[split] = entries
    return records, {"source": hashes, "splits": stats}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    print(json.dumps(dataset(args.root, args.fetch)[1], sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
