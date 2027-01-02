"""Read the two pinned MASSIVE-Agents locales, never execute tool content."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

REV = "b6156972182bdf34e68c5b5dfbfe6d30db82f104"
BASE = (
    "https://huggingface.co/datasets/AmazonScience/massive-agents/resolve/" + REV + "/"
)
FILES = [
    [
        "massive-10k-converted-all-langs-fixed/ko-KR/golden.jsonl",
        23801,
        "f255eb71baa784b4684dab780a13b3d2131879ab",
    ],
    [
        "massive-10k-converted-all-langs-fixed/ko-KR/input.jsonl",
        8057208,
        "d91a47275dc5182206f8cc92658554c5c3c71c0c",
    ],
    [
        "massive-10k-converted-all-langs-fixed/en-US/golden.jsonl",
        20273,
        "618a126bd9960a302fb3d18b1a2ec5bbf251ec60",
    ],
    [
        "massive-10k-converted-all-langs-fixed/en-US/input.jsonl",
        7963440,
        "f857a18e7418b5b61115e43941d88b4abe1c903c",
    ],
]
LANGS = ("ko-KR", "en-US")


def unique(kvs):
    result = dict(kvs)
    if len(result) != len(kvs):
        raise ValueError("duplicate key")
    return result


def check(content, n, oid):
    if (
        len(content) != n
        or hashlib.sha1(b"blob " + str(n).encode() + b"\0" + content).hexdigest() != oid
    ):
        raise ValueError("Unexpected upstream version")
    return hashlib.sha256(content).hexdigest()


def files(root, fetch=False):
    for rel, n, oid in FILES:
        _, lang, kind = rel.split("/")
        path = Path(root) / lang / kind
        if fetch and not path.exists():
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            data = subprocess.check_output(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--max-time",
                    "70",
                    "--retry",
                    "2",
                    "-fsSL",
                    BASE + rel,
                ]
            )
            check(data, n, oid)
            with path.open("xb") as fp:
                fp.write(data)
        content = path.read_bytes()
        yield (
            lang,
            kind,
            check(content, n, oid),
            [json.loads(row, object_pairs_hook=unique) for row in content.splitlines()],
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    for lang, kind, sha, rows in files(args.root, args.fetch):
        print(
            lang,
            kind,
            sha,
            len(rows),
            {k: type(v).__name__ for k, v in rows[0].items()},
            flush=True,
        )


if __name__ == "__main__":
    main()
