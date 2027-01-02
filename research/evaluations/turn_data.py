"""Fresh SGD sample, with separate public inputs and private scoring frames.
See docs/state-revision.md for attribution and sampling details.
"""

import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

FILES = {
    "dev/dialogues_005.json": [1512309, "80ddca2c6ed633e49e2f827c05615e514b62ca17"],
    "dev/dialogues_007.json": [1381473, "5e6e1bb204621cf530228c8a7bd1537b12fc35b2"],
    "dev/dialogues_010.json": [2485450, "319387f58d2c4438a5af1dfc6265352b02051357"],
    "dev/dialogues_015.json": [4295570, "2c7a76d2f4cc9de4210589fc7cb69590e6062ca4"],
    "dev/dialogues_019.json": [4183695, "025f06c4cc014a60387ab7e6d8e2fdbf8d457253"],
    "dev/schema.json": [45576, "17c2be3f31433521f2c3d14ac0db7f0608a79b28"],
    "test/dialogues_005.json": [1908492, "aea90ae354f0e8e5c76a110111ee5e42fcd16676"],
    "test/dialogues_009.json": [1945100, "38ae6b31ef511cd176de68fb0e0e6e25eadae822"],
    "test/dialogues_016.json": [4691169, "7a899b135ef4ebefbb4915b3c9942b91286cd49e"],
    "test/dialogues_024.json": [3814170, "141ff031410ffb7f5175920272b6aaa1886ae365"],
    "test/dialogues_032.json": [3672080, "3c3a81e73ab319d893a31a663ae44149980224ba"],
    "test/schema.json": [54864, "6cb0fc131da22b43bb4672ec89755f19e7d278ff"],
    "train/dialogues_005.json": [2089510, "be8a1381f9fa4691270eb8457cd5e015d3e64e9e"],
    "train/dialogues_009.json": [3177831, "385084755039a68b34c0bb1ecad6d9a4cc5a13fd"],
    "train/dialogues_014.json": [2126844, "2ae55cfa7a91bcfc90e5cbe725743dfcb4774378"],
    "train/dialogues_020.json": [1683144, "c6da57818f88be17322f3a49c4009dfda9b66a42"],
    "train/dialogues_037.json": [4335433, "a84c43b5c84f4f4b81f5e9044a99ce238e0c2ed1"],
    "train/dialogues_068.json": [4761708, "db6c75371ed2344e79955b7bd63076cd25ab33f6"],
    "train/dialogues_090.json": [3272770, "adab26c14bfc8dc7b1f92f9fade54f71dce73cff"],
    "train/dialogues_116.json": [3949443, "5413ad2c0b1bf727d403ede3ac79ced69152e621"],
    "train/schema.json": [75764, "4d5f81f28d15fbbd3d792dd14afc8e46cefb6e4b"],
}
BASE = "https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/"
LIMITS = {"train": 48, "dev": 16, "test": 16}


def clean(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def stamp(obj):
    return hashlib.sha256(
        json.dumps(
            obj,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def validate(data, size, oid):
    if (
        len(data) != size
        or hashlib.sha1(b"blob " + str(size).encode() + b"\0" + data).hexdigest() != oid
    ):
        raise ValueError("Source mismatch")
    return hashlib.sha256(data).hexdigest()


def fetch_all(root, download):
    blobs = {}
    for key, (size, oid) in FILES.items():
        p = Path(root) / key
        if download and not p.exists():
            p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            raw = subprocess.check_output(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--retry",
                    "2",
                    "--max-time",
                    "45",
                    "-fsSL",
                    BASE + key,
                ]
            )
            validate(raw, size, oid)
            with p.open("xb") as stream:
                stream.write(raw)
        blobs[key] = validate(p.read_bytes(), size, oid)
    return blobs


@dataclass(frozen=True)
class Field:
    name: str
    description: str
    categorical: bool
    options: tuple[str, ...]


@dataclass(frozen=True)
class Public:
    service: str
    fields: tuple[Field, ...]
    turns: tuple[tuple[str, str], ...]

    @property
    def users(self):
        return tuple(i for i, (role, _) in enumerate(self.turns) if role == "USER")


def project(row, spec):
    fields = tuple(
        Field(
            s["name"],
            s["description"],
            s["is_categorical"],
            tuple(clean(c) for c in s["possible_values"])
            if s["is_categorical"]
            else (),
        )
        for s in spec["slots"]
    )
    turns = tuple((t["speaker"], t["utterance"]) for t in row["turns"])
    public = Public(spec["service_name"], fields, turns)
    labels = []
    for j in public.users:
        frames = [
            f for f in row["turns"][j]["frames"] if f["service"] == public.service
        ]
        assert len(frames) <= 1
        if not frames:
            labels.append(None)
            continue
        v = frames[0]["state"]["slot_values"]
        assert v.keys() <= {f.name for f in fields}
        labels.append(
            tuple(frozenset(clean(z) for z in v.get(f.name, [])) for f in fields)
        )
    return public, tuple(labels)


def signature(row):
    all_text = clean(" ".join(t["utterance"] for t in row["turns"]))
    users = clean(
        " ".join(t["utterance"] for t in row["turns"] if t["speaker"] == "USER")
    )
    u = re.sub(r"\W", "", users)
    return all_text, {u[j : j + 5] for j in range(len(u) - 4)}


def overlaps(left, right):
    return left[0] == right[0] or 20 * len(left[1] & right[1]) >= 9 * (
        len(left[1]) + len(right[1])
    )


def rank(split, service, row):
    return hashlib.sha256(
        f"476101001:{split}:{service}:{row['dialogue_id']}".encode()
    ).hexdigest()


def sample(root, split, blocked, seen):
    service_map = {
        s["service_name"]: s
        for s in json.loads((root / split / "schema.json").read_bytes())
    }
    choices = defaultdict(list)
    for k in FILES:
        if k.startswith(split + "/dialogues_"):
            for row in json.loads((root / k).read_bytes()):
                for service in row["services"]:
                    if service not in blocked:
                        choices[service].append(row)
    for s, queue in choices.items():
        queue.sort(key=lambda r: rank(split, s, r), reverse=True)
    data = []
    meta = []
    multi = 0
    rejected = 0
    cap = LIMITS[split]
    while any(choices.values()) and len(data) < cap:
        for s in sorted(choices):
            while choices[s]:
                row = choices[s].pop()
                sig = signature(row)
                if any(overlaps(sig, prev) for prev in seen):
                    rejected += 1
                    continue
                seen.append(sig)
                multi += int(len(row["services"]) > 1)
                data.append(project(row, service_map[s]))
                meta.append(rank(split, s, row))
                break
            if len(data) == cap:
                break
    assert data
    if split == "train":
        blocked.update(service_map)
    else:
        blocked.update(d.service for d, _ in data)
    info = {
        "n": len(data),
        "multi": multi,
        "digest": stamp(meta),
        "duplicates": rejected,
        "services": dict(Counter(d.service for d, _ in data)),
    }
    return data, info


def transition(before, after):
    if after:
        if not before:
            return "add"
        return "keep" if before & after else "replace"
    return "remove" if before else "empty"


def stats(data):
    c = Counter()
    for d, labels in data:
        last = [frozenset() for _ in d.fields]
        c["turns"] += len(labels)
        c["calls"] += len(labels) * len(d.fields)
        c["words"] += sum(len(text.split()) for _, text in d.turns)
        for y in labels:
            if y is None:
                continue
            c["frames"] += 1
            c["active_frames"] += int(any(y))
            c["active"] += sum(bool(a) for a in y)
            c.update(transition(a, b) for a, b in zip(last, y, strict=True))
            last = y
    return dict(c)


def dataset(root, download=False):
    root = Path(root)
    files = fetch_all(root, download)
    selected = {}
    parts = {}
    seen = []
    blocked = set()
    for split in LIMITS:
        data, info = sample(root, split, blocked, seen)
        selected[split] = data
        parts[split] = {**info, "counts": stats(data)}
    return selected, {"sources": files, "parts": parts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    print(json.dumps(dataset(args.root, args.fetch)[1], indent=2, sort_keys=True))
