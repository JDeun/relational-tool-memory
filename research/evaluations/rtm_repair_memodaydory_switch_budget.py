"""Regrade stop flags and count dense MACs without target outcomes or tensors."""

import hashlib
import json
import sys
from pathlib import Path

REG = "3dc83f705d028368a6e34eba98a45e2ca6387245"
PARENT = "8c9ea4f41460e18e9d48df6a47a0ab48cfbbffcf54a2d3d400dfab258b403a20"
SOURCE = "rtm-dory2-switch-b8340efd1"


def arithmetic(n, stopped):
    # H=3072, 24 query heads and 8 KV heads of width 128. One row reads
    # two history slots and self. Include projections, attention and readout.
    h, m, k, r, q, v, s = 3072, 12288, 256, 16, 3072, 1024, 3
    if type(n) is not int or type(stopped) is not int or not 0 <= stopped <= n or n < 1:
        raise ValueError("Invalid counts")
    common = {
        "sparseMLP": 2 * s * h * k,
        "biasProjection": 2 * s * k,
        "bridge": 2 * s * h * r,
        "qkvo": 2 * h * q + 2 * s * h * v,
        "attention": 2 * s * q,
    }
    compiled = h * m + m + h
    original = 2 * h * m + h
    guard = h * h + 2 * h
    eligible = compiled - h
    return {
        "common": common,
        "normal13": original,
        "compiled13": compiled,
        "normalTail": sum(common.values()) + original,
        "compiledTail": sum(common.values()) + compiled,
        "extraMACs": n * guard + (n - stopped) * eligible - n * compiled,
        "strictBreakEven": (n * (guard - h)) // eligible + 1,
        "precontractMACs": h * m,
        "gramMACsPartitioned": m * h * h,
        "twoFullGramBytes": 2 * h * h * 8,
        "contractFP64Bytes": m * 8,
        "downFP32Bytes": h * m * 4,
    }


def sealed(folder):
    hashes = {
        line.split()[1]: line.split()[0]
        for line in (folder / "outputs.sha256").read_text().splitlines()
    }
    p = folder / "decisions.json"
    if hashlib.sha256(p.read_bytes()).hexdigest() != hashes["decisions.json"]:
        raise ValueError("Changed decisions")
    obj = json.loads(p.read_text())
    if obj.get("trace", obj.get("digest")) != hashes["trace.json"]:
        raise ValueError("Changed trace")
    return obj


def one(rows, bits):
    if len(rows) != 8 or len(bits) != 8:
        raise ValueError("Expected eight folds")
    n = miss = unknown = folded = bad = 0
    by = []
    for group, previous in zip(rows, bits, strict=True):
        if len(group) != 24 or len(previous) != 24:
            raise ValueError("Unexpected panel size")
        start = n - unknown
        for flags, actual in zip(group, previous, strict=True):
            if len(flags) != 5 or any(type(b) is not bool for b in [*flags, actual]):
                raise ValueError("Non-binary flags")
            pos, neg, exact, lower, upper = flags
            n += 1
            bad += int(not lower or not upper or (pos and neg))
            folded += int(exact != actual)
            unknown += int(not (pos or neg))
            miss += int((pos or neg) and (pos != actual or pos != exact))
        by.append(n - unknown - start)
    return {
        "rows": n,
        "certified": n - unknown,
        "byTool": by,
        "wrong": miss,
        "failedBounds": bad,
        "linearFoldDifferences": folded,
        "valid": bad == 0 and miss == 0,
        "cost": arithmetic(n, n - unknown),
    }


def score(folder):
    doc = sealed(folder)
    prev = sealed(folder.parent / SOURCE)
    if (
        doc["registration"] != REG
        or prev["digest"] != PARENT
        or prev["meta"]["arms"][0] != "positive"
    ):
        raise ValueError("Mismatched input archive")
    truth = [t[0] for t in prev["bits"]]
    return {
        "registration": REG,
        "timed": False,
        "objectiveLabels": False,
        "results": {k: one(doc[k], truth) for k in ("zero", "mean")},
    }


if __name__ == "__main__":
    print(json.dumps(score(Path(sys.argv[1])), allow_nan=False, sort_keys=True))
