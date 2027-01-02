"""Independent streamed verification of fixed CPython compression receipts."""

import zlib

from switch_corpus import catalogue


def _encoded_size(payload, strategy, dictionary):
    """Chunk both directions without introducing any intermediate flushes."""
    args = {"zdict": dictionary} if dictionary is not None else {}
    encoder = zlib.compressobj(
        6, zlib.DEFLATED, zlib.MAX_WBITS, zlib.DEF_MEM_LEVEL, strategy, **args
    )
    wire = bytearray()
    for start in range(0, len(payload), 13):
        wire.extend(encoder.compress(payload[start : start + 13]))
    wire.extend(encoder.flush(zlib.Z_FINISH))
    if bool(wire[1] & 0x20) != (dictionary is not None):
        raise ValueError("Unexpected zlib FDICT flag")
    decoder = zlib.decompressobj(**args)
    decoded = bytearray()
    for start in range(0, len(wire), 17):
        decoded.extend(decoder.decompress(wire[start : start + 17]))
    decoded.extend(decoder.flush())
    if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("Incomplete or trailing compressed stream")
    if decoded != payload:
        raise ValueError("Decompression mismatch")
    return len(wire)


def _rows(values, n):
    if not isinstance(values, list) or len(values) != n:
        raise ValueError("Unexpected receipt dimensions")
    return values


def verify(raw):
    """Recount both streams, excluding separately transmitted dictionary bytes.

    The inactive header_only count measures a four-byte net increase when
    using a dictionary. It does not require identical compressed bodies or
    assume the same effect on every zlib implementation.
    """
    ids = raw["ids"]
    if not isinstance(ids, list) or not ids or len(ids) % 2:
        raise ValueError("Expected a nonempty even list of block references")
    runs = _rows(raw["measurements"], len(ids) // 2)
    # Never open names or positions supplied by a receipt.
    allowed = {
        (r["name"], r["offset"]): r["block"]
        for group in catalogue().values()
        for r in group
    }
    totals = {
        "streams": 0,
        "savings_checked": 0,
        "raw_bytes": 0,
        "compressed_bytes": 0,
        "header_only": 0,
        "inactive_total": 0,
    }
    for i, ref in enumerate(ids):
        name, offset = _rows(ref, 2)
        if not isinstance(name, str) or type(offset) is not int:
            raise ValueError("Invalid block identifier")
        block = allowed.pop((name, offset), None)
        if block is None:
            raise ValueError("Unknown or repeated corpus block")
        pair, member = divmod(i, 2)
        rows = _rows(_rows(runs[pair], 2)[member], 2)
        parts = (block[1024:1152], block[1152:1184], block[1184:1376], block[-512:])
        for active, strategy in enumerate(
            (zlib.Z_HUFFMAN_ONLY, zlib.Z_DEFAULT_STRATEGY)
        ):
            receipts = _rows(rows[active], 4)
            for part, expected in zip(parts, receipts, strict=True):
                plain = _encoded_size(part, strategy, None)
                preset = _encoded_size(part, strategy, block[:1024])
                saving = plain - preset
                if type(expected) is not int or saving != expected:
                    raise ValueError("Wrong recorded stream saving")
                totals["streams"] += 2
                totals["raw_bytes"] += 2 * len(part)
                totals["compressed_bytes"] += plain + preset
                totals["savings_checked"] += 1
                if not active:
                    totals["inactive_total"] += 1
                    totals["header_only"] += int(saving == -4)
    return totals
