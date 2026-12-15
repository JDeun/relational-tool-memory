"""Archive two matching route runs with one copy of the signed executions."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

from rtm_audit_signed_route_transfer import read_record, same_summary


def decompressed_sha(path):
    digest = sha256()
    with gzip.open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare(mac, gb10):
    first, second = read_record(mac), read_record(gb10)
    assert {k: v for k, v in first.items() if k != "summary"} == {
        k: v for k, v in second.items() if k != "summary"
    }
    assert same_summary(first["summary"], second["summary"])
    return {"run": first["run"], "release": first["release"], "forecastSeal": first["forecastSeal"],
            "macUncompressedSha256": decompressed_sha(mac), "gb10UncompressedSha256": decompressed_sha(gb10),
            "gb10Summary": second["summary"]}


def verify(mac, comparison):
    first = read_record(mac)
    match = json.loads(comparison.read_text())
    for name in ("run", "release", "forecastSeal"):
        assert first[name] == match[name]
    assert decompressed_sha(mac) == match["macUncompressedSha256"]
    assert same_summary(first["summary"], match["gb10Summary"])
    reconstruction = {**first, "summary": match["gb10Summary"]}
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"))
    digest = sha256()
    for chunk in encoder.iterencode(reconstruction):
        digest.update(chunk.encode())
    assert digest.hexdigest() == match["gb10UncompressedSha256"]
    return {"run": first["run"], "forecastSeal": first["forecastSeal"], "calls": first["calls"],
            "gb10UncompressedSha256": digest.hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--compare", nargs=2, type=Path, metavar=("MAC", "GB10"))
    modes.add_argument("--verify", nargs=2, type=Path, metavar=("MAC", "COMPARISON"))
    args = parser.parse_args()
    result = compare(*args.compare) if args.compare else verify(*args.verify)
    print(json.dumps(result, indent=2, sort_keys=True))
