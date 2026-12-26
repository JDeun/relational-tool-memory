"""R5617. Collect non-target signed observations via HTTP and MCP, or verify locally."""

import argparse
import gzip
import hashlib
import json
from io import BytesIO
from pathlib import Path

import rtm_carry_online_budget_confirmation_source_tool as tool

REG = "01e6a62c7f2c23da4354c957ee81906747ab91e3"
ROOT = Path(__file__).resolve().parents[1] / "results"
DEST = ROOT / "rtm-autoresearch-5617-confirmation-source-evidence.json"
RAW = DEST.with_suffix(".jsonl.gz")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def line(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def save(path, data):
    if not path.exists():
        with path.open("xb") as fp:
            fp.write(data)
    if path.read_bytes() != data:
        raise ValueError(f"Changed artifact {path.name}")
    return sha(path)


def observe(i, fetch):
    _, _, _, n = tool.design(i)
    rows = [fetch(i, t, p) for t in range(n) for p in (0, 2)]
    first = fetch(i, n, 1)
    second = fetch(i, n, 2)
    preview = fetch(i, n, 2, "preview", first["values"]["dispatch"])
    restored = fetch(i, n, 2, "restore")
    return rows + [first, second, preview, restored]


def features(i, rows):
    _, _, d, n = tool.design(i)
    if len(rows) != 2 * n + 4:
        raise ValueError("Wrong observation count")
    vals = [row["values"] for row in rows]
    prev = vals[:-4]
    first, second, preview, restored = vals[-4:]
    if second != restored or first["dispatch"] != preview["preview-dispatch"]:
        raise ValueError("Route mismatch or failed restoration")
    e = prev[-2]["parser"]
    k = sum(
        x["parser"] == y["parser"] for x, y in zip(prev[::2], prev[1::2], strict=True)
    )
    r, q = first["parser"], second["parser"]
    flag = r ^ preview["parser"]
    passive = first["dispatch"] ^ second["dispatch"] ^ r ^ q
    if flag != passive:
        raise ValueError("Active and passive diagnoses differ")
    return [d, n, k, e, r, q, flag, passive]


def archive(path, producer, count):
    buffer = BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, compresslevel=5) as fp:
        for i in range(count):
            fp.write(line(producer(i)))
            if (i + 1) % 256 == 0:
                print(i + 1, flush=True)
    data = buffer.getvalue()
    if not path.exists():
        return save(path, data)
    if gzip.decompress(path.read_bytes()) != gzip.decompress(data):
        raise ValueError("Observation replay differs")
    return sha(path)


def capture(fetch):
    inputs = []
    calls = {"mcp": 0, "openapi": 0}

    def produce(i):
        rows = observe(i, fetch)
        calls[tool.design(i)[1]] += len(rows)
        inputs.append(features(i, rows))
        return rows

    raw = archive(RAW, produce, tool.EPISODES)
    return save(
        DEST,
        line(
            {
                "run": 5617,
                "registration": REG,
                "namespace": tool.NAMESPACE,
                "raw": raw,
                "calls": calls,
                "columns": ["d", "n", "k", "e", "r", "q", "active", "passive"],
                "features": inputs,
                "verifiedReturns": len(inputs),
                "activePassiveAgreement": len(inputs),
            }
        ),
    )


def records(path, count):
    with gzip.open(path, "rb") as fp:
        for _ in range(count):
            yield json.loads(next(fp))
        if fp.read():
            raise ValueError("Extra rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        with tool.tools() as read:
            print(capture(read))
    else:
        if not RAW.exists() or not DEST.exists():
            raise FileNotFoundError("Collect signed observations first")
        print(capture(tool.replay))
