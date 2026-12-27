"""MACKEREL. A finite escape word instead of an external success bitmap.

The arithmetic audit uses eight parallel 16-bit lanes of a Python integer,
one for each (c,x,w) bit triple. Buffer accounting uses actual packed-array
payloads separately. Neither calculation measures process memory.
"""

import json
from array import array
from typing import NamedTuple

import rtm_repair_memodaydory_fluke as k

N = 512
LANES = 8
ONES = sum(1 << (16 * i) for i in range(LANES))
MAG = ONES * k.MASK
BITS = tuple(sum(((i >> j) & 1) << (16 * i) for i in range(LANES)) for j in range(3))
ALL = BITS[0] | (BITS[1] << 1) | (BITS[2] << 2)
TWO = BITS[1] | (BITS[2] << 1)


def marker(fmt):
    # FLUKE uses low magnitudes 0 through 2*(unit+1)-1 for either sign.
    code = 2 * (fmt.unit + 1)
    if code >= fmt.limit:
        raise ValueError("finite escape code unavailable")
    return code


class Batch(NamedTuple):
    cells: tuple
    old: int | None
    extra: int | None


def encode(fmt, words, start):
    """Start 0 writes three signs. Start 1 is direct x,w after consuming c."""
    if start not in (0, 1) or len(words) != 3 or not all(fmt.finite(w) for w in words):
        raise ValueError("three finite words and a valid starting slot required")
    cells = [w * ONES for w in words]
    if any((w & k.MASK) > fmt.unit for w in words[start:]):
        old = cells[start]
        cells[start] = marker(fmt) * ONES
        return Batch(tuple(cells), old, ALL if start == 0 else TWO)
    for j in range(start, 3):
        zero = k.encode(fmt, words[j], 0, fmt.unit)
        cells[j] = (zero * ONES) | (BITS[j] << 15)
    return Batch(tuple(cells), None, None)


def escaped(fmt, cells, start):
    """Route by primary storage only. All lanes have identical source magnitudes."""
    return cells[start] == marker(fmt) * ONES


def first(fmt, batch):
    if escaped(fmt, batch.cells, 0):
        # Mask after shifting to discard cross-lane carry from the next c.
        c = batch.extra & ONES
        return c, batch._replace(extra=(batch.extra >> 1) & (3 * ONES))
    return (batch.cells[0] >> 15) & ONES, batch


def finish(fmt, batch, start):
    cells = list(batch.cells)
    if escaped(fmt, cells, start):
        cells[start] = batch.old
        return tuple(cells), batch.extra & ONES, (batch.extra >> 1) & ONES
    x, w = ((cells[j] >> 15) & ONES for j in (1, 2))
    for j in range(start, 3):
        # Sign is the only lane-dependent bit. Verify that invariant before
        # applying the same inverse of the magnitude to every lane.
        magnitude = cells[j] & k.MASK
        if cells[j] & MAG != magnitude * ONES:
            raise ArithmeticError("lane magnitudes disagree")
        original, _ = k.decode(fmt, magnitude, fmt.unit)
        cells[j] = original * ONES
    return tuple(cells), x, w


def check_row(fmt, words, start):
    batch = encode(fmt, words, start)
    overflow = any((w & k.MASK) > fmt.unit for w in words[start:])
    if (
        escaped(fmt, batch.cells, start) != overflow
        or (batch.old is not None) != overflow
    ):
        raise ArithmeticError("routing failure")
    if start == 0:
        c, batch = first(fmt, batch)
        if c != BITS[0]:
            raise ArithmeticError("wrong first bit")
    if batch.extra != (TWO if overflow else None):
        raise ArithmeticError("wrong exception payload after action")
    restored, x, w = finish(fmt, batch, start)
    if restored != tuple(v * ONES for v in words) or (x, w) != BITS[1:]:
        raise ArithmeticError("word or report changed")
    return overflow


def audit_words(fmt):
    sentinel = marker(fmt)
    try:
        k.decode(fmt, sentinel, fmt.unit)
    except ValueError:
        pass
    else:
        raise ArithmeticError("reserved code was in use")
    counts = [0, 0, 0]
    direct = [0, 0, 0]
    finite = 0
    zeros = 0
    for word in range(2 * k.SIGN):
        if not fmt.finite(word):
            continue
        finite += 1
        zeros += int((word & k.MASK) == 0)
        # Independent exact value check includes signed zeros and subnormals.
        outside = fmt.magnitude(word & k.MASK) > 1
        if outside != ((word & k.MASK) > fmt.unit):
            raise ArithmeticError("magnitude order")
        if not outside:
            for bit in (0, 1):
                val = k.encode(fmt, word, bit, fmt.unit)
                if (
                    val & k.MASK == sentinel
                    or not fmt.finite(val)
                    or k.decode(fmt, val, fmt.unit) != (word, bit)
                ):
                    raise ArithmeticError("invalid FLUKE carrier")
        for j in range(3):
            row = [0, k.SIGN, fmt.unit]
            row[j] = word
            over = check_row(fmt, row, 0)
            coded = check_row(fmt, row, 1)
            if over != outside or coded != (outside and j > 0):
                raise ArithmeticError("incorrect fallback")
            counts[j] += LANES * over
            direct[j] += LANES * coded
    if zeros != 2 or finite != 2 * fmt.limit:
        raise ArithmeticError("incomplete word enumeration")
    return {
        "marker": sentinel,
        "marker_hex": hex(sentinel),
        "finite": finite,
        "signed_zeros": zeros,
        "rows_per_path": 3 * finite * LANES,
        "fallback_by_position": counts,
        "two_slot_fallback": direct,
    }


def dense(bits):
    return bytearray((bits + 7) // 8)


def size(buf):
    return memoryview(buf).nbytes


def locator(n, positions):
    """Ordinal of the side record for each row. Used only after escape."""
    e = len(positions)
    if e <= 1 or e == n:
        return bytearray()
    out = bytearray(n) if e <= 256 else array("H", [0]) * n
    for rank, row in enumerate(positions):
        out[row] = rank
    return out


def write_bits(data, i, value, width):
    # One or two bits per entry divide a byte exactly. Buffers start at zero.
    byte, offset = divmod(i * width, 8)
    data[byte] |= value << offset


def read_bits(data, i, width):
    byte, offset = divmod(i * width, 8)
    return (data[byte] >> offset) & ((1 << width) - 1)


def storage(n, e):
    if n <= 0 or n > 65535 or not 0 <= e <= n:
        raise ValueError("invalid block size or exception count")
    # Interleave exception positions. A sequential scan needs only a cursor.
    positions = (
        sorted((73 * i + 19) % n for i in range(e)) if n == N else list(range(e))
    )
    lookup = locator(n, positions)
    words = array("H", [0]) * e
    side = bytearray(e)
    bitmap = dense(n)
    direct = dense(2 * n)
    # Packed alternative allocates a new array while the old byte payload
    # remains live. The byte-per-exception layout instead shifts in place.
    compact = dense(2 * e)
    if words.itemsize != 2:
        raise ArithmeticError("need a 16-bit unsigned short")
    # Exercise real side arrays. An arbitrary finite FP16 escape layout
    # suffices here since each of the two formats occupies two bytes.
    fmt = k.FORMATS["fp16"]
    tag = marker(fmt)
    first_word = array("H", [0]) * n
    for rank, row in enumerate(positions):
        words[rank] = fmt.unit + 1 + (row % (fmt.limit - fmt.unit - 1))
        first_word[row] = tag
        side[rank] = row % 8
        write_bits(bitmap, row, 1, 1)
    for row in range(n):
        write_bits(direct, row, (row % 8) >> 1, 2)
    for rank in range(e):
        side[rank] >>= 1
        write_bits(compact, rank, side[rank], 2)
    cursor = 0
    for row in range(n):
        escaped_here = first_word[row] == tag
        if escaped_here != bool(read_bits(bitmap, row, 1)):
            raise ArithmeticError("bitmap disagrees with escape")
        if escaped_here:
            recovered = lookup[row] if lookup else row if e == n else 0
            # The packed HALIBUT bitmap can supply a rank without a new
            # ordinal table. This implementation rereads its preceding bytes.
            byte, offset = divmod(row, 8)
            rank = sum(bitmap[j].bit_count() for j in range(byte))
            rank += (bitmap[byte] & ((1 << offset) - 1)).bit_count()
            if rank != cursor:
                raise ArithmeticError("bitmap rank disagrees with sequential scan")
            if recovered != cursor or side[cursor] != read_bits(direct, row, 2):
                raise ArithmeticError("wrong random-access ordinal")
            if side[recovered] != read_bits(compact, cursor, 2):
                raise ArithmeticError("wrong compact payload")
            first_word[row] = words[recovered]
            if first_word[row] != fmt.unit + 1 + (row % (fmt.limit - fmt.unit - 1)):
                raise ArithmeticError("restored wrong word")
            cursor += 1
    if cursor != e:
        raise ArithmeticError("missing exception")
    index_bits = 0 if e <= 1 or e == n else n * (e - 1).bit_length()
    index_bytes = size(lookup)
    sequential = {
        "escape": size(words) + size(side),
        "bitmap": size(bitmap) + size(side),
        "direct": size(direct),
    }
    bits = {"escape": 18 * e, "bitmap": n + 2 * e, "direct": 2 * n}

    def indexed(layout, extra):
        return {k: v + (0 if k == "direct" else extra) for k, v in layout.items()}

    return {
        "bits": bits,
        "bytes": sequential,
        "indexed_bits": indexed(bits, index_bits),
        "indexed_bytes": indexed(sequential, index_bytes),
        "compact_bytes": {
            "escape": size(words) + size(compact),
            "bitmap": size(bitmap) + size(compact),
            "direct": size(direct),
        },
        "ordinal_bytes": index_bytes,
        "cursor_bits": e.bit_length(),
        "rank_scan_worst_case": {
            "escape_prior_words": n - 1 if index_bytes else 0,
            "bitmap_bytes": size(bitmap) if index_bytes else 0,
        },
        "extra_compaction_bytes": size(compact),
        "before_c_bits": {"escape": 19 * e, "bitmap": n + 3 * e},
    }


def intervals(values):
    ranges = []
    for i, v in enumerate(values):
        if not ranges or ranges[-1][2] != v:
            ranges.append([i, i, v])
        else:
            ranges[-1][1] = i
    return ranges


def sweep(n):
    rows = [storage(n, e) for e in range(n + 1)]
    comparisons = {}
    for key in ("bits", "bytes", "indexed_bits", "indexed_bytes", "compact_bytes"):
        series = [row[key] for row in rows]
        comparisons[key] = {
            name: intervals(
                [(p["escape"] > p[name]) - (p["escape"] < p[name]) for p in series]
            )
            for name in ("bitmap", "direct")
        }
        # For e total exceptions, any 0..e can still need an escape after
        # dropping c. Indexed layouts need not be monotone at a full block.
        best = worst = 0
        ordering = []
        for i, p in enumerate(series):
            v = p["escape"]
            best = min(best, v) if i else v
            worst = max(worst, v)
            ordering.append(
                "tie"
                if best == worst
                else "can_cost_more"
                if worst > v
                else "never_more"
            )
        comparisons[key]["two_slot"] = intervals(ordering)
    boundaries = sorted(
        {
            i
            for group in comparisons.values()
            for spans in group.values()
            for a, b, _ in spans
            for i in (a, b)
        }
    )
    return {
        "checked": n + 1,
        "comparisons": comparisons,
        "boundaries": {str(i): rows[i] for i in boundaries},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "words": {key: audit_words(fmt) for key, fmt in k.FORMATS.items()},
                "block": sweep(N),
                "accounting": {
                    "shared_matrix_bytes": N * 6,
                    "range": "Each inclusive range is [start,end,comparison]. -1 means escape is smaller, 0 equal, +1 larger. Every count is between actions unless marked before_c.",
                    "two_slot": "A direct policy consumes c immediately and encodes x,w in slots 1,2 with the escape on slot 1. Its cost is the same formula at e2 in 0..e. Ordering refers to this policy versus three-slot escape. Equal e2 and e always tie.",
                    "auxiliary": "Excludes common matrix. Sequential scan keeps a side cursor. Indexed includes a row-to-ordinal table after checking the escape or bitmap. It is unnecessary for zero, one or all rows escaping. An alternative is to count earlier markers on intact input, using the sequential payload and extra reads. The ordinal table is one possible implementation.",
                    "bytes": "Actual contiguous buffer lengths. Each exception has one byte for signs, shifted in place after c. Escape also saves one 16-bit original. Compact repacks two bits per exception into a new temporary array. Dense direct uses two bits per row.",
                    "limitations": "Eight-lane integers are verification scratch. Payload excludes Python objects, spare allocation capacity, input buffers and working registers. No peak RSS or time measurement. Each position varies separately while the other two stay fixed.",
                },
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
