"""Second CPython source split for the dictionary intervention study.

Names are relative to the standard library, ordered by package then path.
Only immediate Python source files in the listed packages are read.
"""

import hashlib
import sysconfig
from pathlib import Path

import switch_corpus

_PACKAGES = {
    "a": ("asyncio",),
    "b": ("unittest", "logging"),
    "c": ("idlelib",),
    "d": ("multiprocessing", "importlib"),
}


def _files():
    root = Path(sysconfig.get_path("stdlib"))
    for group, packages in _PACKAGES.items():
        for package in packages:
            for path in sorted((root / package).glob("*.py")):
                yield group, path.relative_to(root).as_posix(), path.read_bytes()


def manifests():
    """Include short sources with no complete blocks for reproducibility."""
    return {
        name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for _, name, data in _files()
    }


def catalogue():
    """Reject reused names and preserve only first occurrences of unseen suffixes."""
    old_names = set()
    suffixes = set()
    for rows in switch_corpus.catalogue().values():
        for row in rows:
            old_names.add(row["name"])
            suffixes.add(row["block"][1536:])
    result = {group: [] for group in _PACKAGES}
    for group, name, data in _files():
        if name in old_names:
            continue
        for offset in range(1024, len(data) - 2048 + 1, 2048):
            block = data[offset : offset + 2048]
            suffix = block[1536:]
            if suffix in suffixes:
                continue
            suffixes.add(suffix)
            result[group].append({"name": name, "offset": offset, "block": block})
    return result
