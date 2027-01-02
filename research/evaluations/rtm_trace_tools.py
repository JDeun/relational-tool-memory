"""Four in-memory transfer tools with separate inspection and workload records."""

import bz2
import gzip
import json
import plistlib
import zlib
from numbers import Integral
from xml.parsers.expat import ExpatError

import numpy as np
import rtm_dispatch_score as dispatch

FAMILIES = ("zlib", "csv", "compression", "document")
RECORDS = 24


def _index(value, allowed):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value not in allowed
    ):
        raise ValueError("Unregistered state, check, action or record")
    return int(value)


def _record(family, n):
    if family == "compression":
        return f"Shipment {n:03d} ready at loading bay {1 + n % 5}".encode()
    if family == "document":
        return {"item": f"book-{n:03d}", "shelf": f"West & North {1 + n % 7}"}
    raise ValueError("Unknown transfer tool")


def _encode(family, version, value):
    if family == "compression":
        # Fix the header timestamp so comparing two encodings is deterministic.
        return gzip.compress(value, mtime=0) if version == 0 else bz2.compress(value)
    if version == 0:
        return json.dumps(value, sort_keys=True).encode("utf-8")
    return plistlib.dumps(value, fmt=plistlib.FMT_XML)


def _decode(family, version, wire):
    """Use the assigned decoder only. Do not detect or retry other formats."""
    try:
        if family == "compression":
            return gzip.decompress(wire) if version == 0 else bz2.decompress(wire)
        if version == 0:
            return json.loads(wire.decode("utf-8"))
        return plistlib.loads(wire, fmt=plistlib.FMT_XML)
    except (OSError, ValueError, EOFError, ExpatError, zlib.error) as exc:
        raise ValueError(f"{type(exc).__name__}: {exc}") from exc


def inspect(family, state, k):
    """Probe record zero with the R5959 sender (1) or loop (3) check."""
    state = _index(state, range(4))
    k = _index(k, (1, 3))
    if family in FAMILIES[:2]:
        return dispatch.inspect(family, state, k)
    original = _record(family, 0)
    sender, receiver = divmod(state, 2)
    wire = _encode(family, sender, original)
    if k == 1:
        return int(wire == _encode(family, 0, original))
    try:
        return int(_decode(family, receiver, wire) == original)
    except ValueError:
        return 0


def execute(family, state, n, action):
    """Run one selected transfer, returning outcome, call count and receipt."""
    state = _index(state, range(4))
    n = _index(n, range(1, RECORDS + 1))
    action = _index(action, range(3))
    if family in FAMILIES[:2]:
        return dispatch.execute(family, state, n, action)
    sender, receiver = divmod(state, 2)
    original = _record(family, n)
    wire = _encode(family, sender, original)
    calls = 2
    try:
        if action:
            decoded = _decode(family, action - 1, wire)
            wire = _encode(family, 2 - action, decoded)
            calls += 2
        result = _decode(family, receiver, wire)
    except ValueError as exc:
        return 1, calls, str(exc)
    if result != original:
        raise ArithmeticError("Unexpected silent corruption")
    return 0, calls, repr(result)


def table():
    """Enumerate four states (AA, AB, BA, BB) and all three single attempts."""
    bits = np.empty((4, 4, 2), dtype=np.uint8)
    status = np.empty((4, 4, 3, RECORDS), dtype=np.uint8)
    evidence = []
    for f, family in enumerate(FAMILIES):
        for state in range(4):
            bits[f, state] = inspect(family, state, 1), inspect(family, state, 3)
            for action, row in np.ndindex(3, RECORDS):
                outcome, _, receipt = execute(family, state, row + 1, action)
                if outcome not in (0, 1) or not receipt:
                    raise ArithmeticError(
                        "Expected an exact transfer or explicit rejection"
                    )
                status[f, state, action, row] = outcome
                evidence.append(receipt)
    receipts = np.asarray(evidence, dtype=str).reshape(status.shape)
    return {"bits": bits, "status": status, "receipts": receipts}
