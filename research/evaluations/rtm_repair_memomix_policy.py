"""R7990. Freeze noisy recheck votes for two prior panels without scoring."""

import hashlib

import numpy as np
import rtm_repair_memogatehold_data as newer
import rtm_repair_memomix_read as read
import rtm_repair_memotransfercheck_policy as older
from rtm_repair_memogatelearn_policy import audits
from rtm_repair_memoreviseorder_policy import RATES

io, PINS = newer.io, newer.PINS
REG = "d4d2baffaf26425875a263437ca66762acdc48a5"
ERROR = np.array([0, 0.10, 0.25, 0.45])
DIRECT = (1, 2, 5, 6, 7, 8)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memomix-{label}.json"


DEST = file(7990, "policy")


def panels():
    return [
        io.load(src.file(n, "policy"), PINS[n])
        for src, n in ((older.src, 7969), (newer, 7984))
    ]


def check_inputs(x, returns):
    m = x["margins"]
    if (
        m.shape != (2, 3, 64, 2, 2, 2, 17)
        or not np.isfinite(m).all()
        or returns.shape != (64, 2, 2)
    ):
        raise ValueError("Invalid readout or recheck")
    np.testing.assert_array_equal(x["profile"], audits()[2])
    np.testing.assert_array_equal(x["rates"], RATES)
    np.testing.assert_array_equal(x["vote"], read._sign(m))
    same = returns[..., 0] == returns[..., 1]
    for s, o in np.ndindex(2, 2):
        block = m[:, :, same[:, s ^ o], o]
        np.testing.assert_array_equal(np.diff(block, axis=3 + s), 0)
    return m


def fingerprint(m):
    # Unchanged values use the original sign for every rule. For a changed
    # version fix all five decisions in audit-major order, in bounded chunks.
    out = np.empty((2, 3, 32), np.uint8)
    i, k = np.indices((13, 13)).reshape(2, 169, 1)
    for slot, prof in np.ndindex(2, 3):
        before = m[:, :, prof]
        after = np.flip(before, axis=4 + slot)
        digest = hashlib.sha256()
        a, b = before.ravel(), after.ravel()
        for start in range(0, len(a), 2048):
            u = slice(start, start + 2048)
            digest.update(read.decisions(a[u], b[u], i, k).tobytes())
        out[slot, prof] = np.frombuffer(digest.digest(), np.uint8)
    return out


def policy(xs, ys):
    m = np.stack([check_inputs(x, y["returns"]) for x, y in zip(xs, ys, strict=True)])
    if m.shape[0] != 2:
        raise ValueError("Need two panels")
    return {
        "digest": fingerprint(m),
        "unchanged": read._sign(m),
        "error": ERROR,
        "profile": audits()[2],
    }


def report():
    ys = [
        io.load(src.file(n, "score"), PINS[n])
        for src, n in ((older.src, 7970), (newer, 7985))
    ]
    return {
        "run": 7990,
        "registration": REG,
        "sources": [PINS[n] for n in (7969, 7970, 7984, 7985)],
        "readers": older.METHODS,
        "methods": read.NAMES,
        "layout": "Decisions for unchanged versions. For flipped versions SHA256 over int8 decision chunks by slot and profile. One random recheck, original chronology and trust. Only the returns arrays are used from the score archives.",
    }, policy(panels(), ys)


if __name__ == "__main__":
    io.save(DEST, *report())
