"""Validate the *format* of public JETTY commitments, or check bytes on GB10.

The default never opens experimental records. No input, label, forecast,
activation or private evaluation file belongs in the GitHub tree.
"""

import argparse
import hashlib
import re
from pathlib import Path

PHASES = {
    "seed": ["seed.bin"],
    "history": ["history.json", "prompts.json"],
    "branches": ["branches.json"],
    "train": ["train.json"],
    "capture": ["capture.npz", "capture.json"],
    "policy": ["policy.npz", "policy.json", "choices.json"],
    "expectation": ["expectation.json"],
    "probes": ["probes.json"],
    "forecast": ["forecast.npz", "forecast.json", "predictions.json"],
    "targets": ["targets.json"],
    "replay": ["stats.json"],
    "grade": ["summary.json"],
}


def audit(root: Path, device: Path | None = None):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected the public digest directory")
    if {f.name for f in root.iterdir()} != {k + ".sha256" for k in PHASES}:
        raise ValueError("Missing or non-digest file")
    count = 0
    for stage, names in PHASES.items():
        file = root / (stage + ".sha256")
        if file.is_symlink() or not file.is_file():
            raise ValueError("Expected a regular digest file")
        data = file.read_bytes().decode("ascii")
        for name, line in zip(names, data.splitlines(keepends=True), strict=True):
            if not re.fullmatch(r"[a-f0-9]{64}  " + re.escape(name) + r"\n", line):
                raise ValueError("Invalid digest or filename")
            if device is not None:
                record = device / name
                if record.is_symlink() or not record.is_file():
                    raise ValueError("Missing private record")
                digest = hashlib.sha256()
                with record.open("rb") as stream:
                    for block in iter(lambda: stream.read(1048576), b""):
                        digest.update(block)
                if digest.hexdigest() != line[:64]:
                    raise ValueError("Digest mismatch")
            count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", type=Path)
    args = parser.parse_args()
    print(
        "verified bytes" if args.device else "format only",
        audit(args.root, args.device),
    )
