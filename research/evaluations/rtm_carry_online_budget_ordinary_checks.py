"""Verify the R4853 sequence, per-suite preservation and labelled choices."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path("research/results")
INPUT = ROOT / "rtm-autoresearch-4853-ordinary.jsonl"
SIZES = {
    "ARC-Challenge": 128,
    "MMLU": 228,
    **{f"Belebele/{s}": 64 for s in ("eng_Latn", "jpn_Jpan", "kor_Hang", "spa_Latn")},
}
FIXTURE = "fb937446fdb060f2f3c6a5f3d2e656675a8c943fa390ce9f413618f7779a2217"
LOCK = "2d96aa2ce7604095dfa682712b8432cde0cd9d5ab31355881be8a4037ccc48e3"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check(path, fixture=None, partial=False):
    data = [json.loads(line) for line in path.read_bytes().splitlines()]
    header = data[0]
    assert header["cases"] == 612 and header["run"] == 4853 and header["smoke"] is False
    assert (
        header["model"] == "Qwen/Qwen3.5-0.8B-Base"
        and header["revision"] == "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
    )
    assert header["registration"] == "10ba61e507837ee059933f1c433c8b07d8e7fa2b"
    assert header["choices"] == [357, 417, 351, 414] and header["fixture"] == FIXTURE
    assert (
        header["source"]
        == LOCK
        == sha(ROOT / "rtm-autoresearch-4812-evidence-score.json")
    )
    if fixture:
        assert sha(fixture) == FIXTURE
        public = json.loads(fixture.read_text())["public"]
        assert {k: len(v) for k, v in public.items()} == SIZES
    before = [r["before"] for r in data[1:613]]
    assert len(before) == 612
    sets = {k: {"correct": 0, "verified": 0, "baseline": 0} for k in SIZES}
    for sample in before:
        k, j = sample["suite"], sample["index"]
        assert 0 <= j < SIZES[k] and j == sets[k]["baseline"]
        sets[k]["baseline"] += 1
        assert re.fullmatch("[0-9a-f]{64}", sample["sha"])
        scores = sample["choices"]
        assert len(scores) == 4 and all(math.isfinite(x) for x in scores)
        assert isinstance(sample["correct"], bool)
        if fixture:
            assert (scores.index(max(scores)) == int(public[k][j]["label"])) == sample[
                "correct"
            ]
        sets[k]["correct"] += int(sample["correct"])
    n = 0
    events = []
    for row in data[613:]:
        if row == {"verified": 612}:
            assert n == 612 and row is data[-1]
        elif len(events) * 12 == n:
            assert n < 612
            item = row["read"]
            assert item["seed"] == 331301 + len(events) % 5
            assert item["failedReadChecked"] == (n == 0)
            assert 0 <= item["error"] < 1e-8
            assert all(
                math.isfinite(item[k]) and item[k] >= 0
                for k in ("zeroEffect", "reverseEffect")
            )
            events.append(item)
        else:
            assert row["after"] == before[n]
            sets[before[n]["suite"]]["verified"] += 1
            n += 1
    complete = (
        len(data) == 1277
        and n == 612
        and len(events) == 51
        and data[-1] == {"verified": 612}
    )
    if not partial:
        assert complete
    return {
        "registration": header["registration"],
        "run": 4853,
        "source": sha(path),
        "complete": complete,
        "suites": sets,
        "matching": n,
        "reads": len(events),
        "seeds": sorted({r["seed"] for r in events}),
        "maxReaderError": max((e["error"] for e in events), default=None),
        "changedWhenZeroed": sum(r["zeroEffect"] > 0 for r in events),
        "changedWhenReversed": sum(r["reverseEffect"] > 0 for r in events),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--path", type=Path, default=INPUT)
    p.add_argument("--partial", action="store_true")
    if not __debug__:
        p.error("Assertions required")
    args = p.parse_args()
    print(
        json.dumps(
            check(args.path, args.fixture, args.partial),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
