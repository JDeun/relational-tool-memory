"""Load the one numerical response-time table in the pinned WS-DREAM archive."""

import hashlib
import re
import stat
import warnings
import zipfile
import zlib
from pathlib import Path

import numpy as np

ZIP_BYTES = 300_834_476
ZIP_MD5 = "7a4934234a97e3103d2854034fbe1d1c"
# File columns: user, service, time, response in seconds.
DIMS = (142, 4500, 64)
CHUNK = 2 << 20
_SPACE = rb"[ \t\r\v\f]"
_ID = rb"[+-]?[0-9]+(?:\.0*)?"
_VALUE = rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?"
_ROW = (_ID + _SPACE + rb"+") * 3 + _VALUE
# Check boundaries before fromstring, which otherwise flattens a 3+5 column pair.
_BAD_ROW = re.compile(rb"(?m)^(?!" + _SPACE + rb"*(?:" + _ROW + _SPACE + rb"*)?$)")


def _member(archive):
    matches = [
        item
        for item in archive.infolist()
        if item.filename.replace("\\", "/").split("/")[-1].casefold() == "rtdata.txt"
    ]
    if len(matches) != 1:
        raise ValueError("expected exactly one response-time member")
    item = matches[0]
    parts = item.filename.replace("\\", "/").split("/")
    if (
        any(p in {"", ".", ".."} or ":" in p for p in parts)
        or item.flag_bits & 1
        or stat.S_ISLNK(item.external_attr >> 16)
    ):
        raise ValueError("unsafe response-time member")
    return item


def _rows(stream, digest, chunk):
    first = True
    while data := stream.read(chunk):
        if not data.endswith(b"\n"):
            tail = stream.readline(4096)
            if len(tail) == 4096 and not tail.endswith(b"\n"):
                raise ValueError("oversized numeric record")
            data += tail
        digest.update(data)
        if first:
            data = data.removeprefix(b"\xef\xbb\xbf")
            first = False
        if _BAD_ROW.search(data):
            raise ValueError("invalid numeric row or field count")
        data = data.strip()
        if not data:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                values = np.fromstring(data, dtype=np.float64, sep=" ")
        except (ValueError, Warning):
            raise ValueError("numeric parsing failed") from None
        if values.size % 4 or not np.isfinite(values).all():
            raise ValueError("nonfinite or malformed observations")
        yield values.reshape(-1, 4)


def _base(lo, hi, size):
    zero = 0 <= lo and hi < size
    one = 1 <= lo and hi <= size
    if zero == one:
        raise ValueError("coordinate base is ambiguous or inconsistent")
    return int(one)


def _read(stream, dims, chunk):
    users, services, times = dims
    # +inf means no row yet. -inf marks disagreement. Keep raw finite values
    # until compaction so the duplicate rule also applies to nonpositive rows.
    # Keep one spare cell on each axis until the first or last endpoint is known.
    store = np.full((users + 1, times + 1, services + 1), np.inf, dtype=np.float64)
    flat = store.ravel()
    lo = np.array(dims)
    hi = np.full(3, -1)
    digest = hashlib.sha256()
    total = positive = negative = conflicts = 0
    doubled = set()
    for rows in _rows(stream, digest, chunk):
        ids = rows[:, :3]
        if (ids < 0).any() or (ids > dims).any():
            raise ValueError("out-of-range coordinate")
        labels = ids.astype(np.int64)
        if not np.array_equal(ids, labels):
            raise ValueError("nonintegral coordinate")
        lo = np.minimum(lo, labels.min(axis=0))
        hi = np.maximum(hi, labels.max(axis=0))
        u, s, t = labels.T
        idx = (u * (times + 1) + t) * (services + 1) + s
        latency = rows[:, 3]
        valid = latency > 0
        order = np.argsort(idx, kind="stable")
        keys = idx[order]
        first = np.r_[True, keys[1:] != keys[:-1]]
        # First write each unseen coordinate once. Resolve only repeat rows
        # individually, including repeats spanning a stream chunk boundary.
        fresh = first & np.isposinf(flat[keys])
        flat[keys[fresh]] = latency[order[fresh]]
        for j in order[~fresh]:
            slot = int(idx[j])
            if slot in doubled:
                raise ValueError("more than two entries at a duplicate coordinate")
            doubled.add(slot)
            if flat[slot] != latency[j]:
                conflicts += 1
                flat[slot] = -np.inf
        total += len(idx)
        positive += int(valid.sum())
        negative += int(np.count_nonzero(latency < 0))
    if not total:
        raise ValueError("empty response-time table")
    user, service, time = [_base(*triple) for triple in zip(lo, hi, dims, strict=True)]
    out = flat[: users * times * services].reshape(users, times, services)
    # Each destination starts at or before its source, never past a later source.
    # Copy one complete row to cover partial overlap and avoid a second full tensor.
    usable = 0
    for i in range(users):
        for j in range(times):
            row = store[i + user, j + time, service : service + services].copy()
            row[(~np.isfinite(row)) | (row <= 0)] = np.nan
            usable += int(np.isfinite(row).sum())
            out[i, j] = row
    return out, {
        "member_sha256": digest.hexdigest(),
        "rows": total,
        "positive": positive,
        "nonpositive": total - positive,
        "negative": negative,
        "zero": total - positive - negative,
        "unique": total - len(doubled),
        "equal_duplicates": len(doubled) - conflicts,
        "conflicts": conflicts,
        "usable": usable,
        "absent": out.size - total + len(doubled),
        "bases": {"user": user, "service": service, "time": time},
        "shape": list(out.shape),
    }


def _load(source, dims, size, expected_md5, chunk=CHUNK):
    if source.seek(0, 2) != size:
        raise ValueError("unexpected archive size")
    source.seek(0)
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    while buf := source.read(CHUNK):
        md5.update(buf)
        sha.update(buf)
    if md5.hexdigest() != expected_md5:
        raise ValueError("unexpected archive checksum")
    try:
        with (
            zipfile.ZipFile(source) as archive,
            archive.open(_member(archive)) as member,
        ):
            out, meta = _read(member, dims, chunk)
    except (zipfile.BadZipFile, RuntimeError, OSError, EOFError, zlib.error):
        raise ValueError("invalid archive or response-time member") from None
    meta["zip_sha256"] = sha.hexdigest()
    return out, meta


def load(path):
    """Return contiguous float64 [user,time,service] seconds and structural counts."""
    try:
        with Path(path).open("rb") as source:
            return _load(source, DIMS, ZIP_BYTES, ZIP_MD5)
    except OSError:
        raise ValueError("archive unavailable") from None
