"""R7611. Four shared-history families of location and ordering rules."""

from functools import partial


def _ray(dr, dc, board):
    """Read two cells beyond the beacon on a wrapped four by four grid."""
    i, j = divmod(board.index("@"), 4)
    return "".join(board[4 * ((i + k * dr) % 4) + (j + k * dc) % 4] for k in (1, 2))


def _tag(rank, events):
    """Each adjacent pair is a priority digit followed by the event label."""
    queue = sorted(zip(events[::2], events[1::2], strict=True))
    return queue[rank - 1][1]


def _priority(order, stream):
    return "".join(sorted(stream, key=order.index))


def _dispatch(modes, first, second, third):
    """Serve three queues in reverse order. Each has its own FIFO or LIFO rule."""
    queues = [
        s if m == "F" else s[::-1]
        for m, s in zip(modes, (first, second, third), strict=True)
    ]
    return "".join(reversed(queues))


def factory() -> tuple:
    """Return names, callables and three argument tuples without executing any query."""
    rows = []
    origin = ("@xzyyxqxzmzhxyry",)
    repeat = ("@cedbbfdegedacja",)
    for title, dr, dc, question in (
        (("north beacon ray", "south beacon ray"), -1, 0, "abcdefghijklmno@"),
        (("east beacon ray", "west beacon ray"), 0, 1, "pigra@mstulavole"),
        (("northeast beacon ray", "southwest beacon ray"), -1, 1, "windra@nmistfrog"),
        (("northwest beacon ray", "southeast beacon ray"), -1, -1, "wavehopes@ltreef"),
    ):
        reads = (partial(_ray, dr, dc), partial(_ray, -dr, -dc))
        rows.append((title, reads, origin, repeat, (question,)))

    origin = ("4d2b6a8c1a7d3c5b",)
    repeat = ("6h8g2f4f3e1e5g7h",)
    for rank, question in enumerate(
        (
            "5o1k7s2m4u3j8z6t",
            "1l3i7w5q6n8t4y2p",
            "8l6u4o3v7p1q5s2i",
            "7i6m5r1k2n8w3p4x",
        ),
        1,
    ):
        ranks = (rank, 9 - rank)
        title = tuple(f"event label at priority rank {x}" for x in ranks)
        reads = tuple(partial(_tag, x) for x in ranks)
        rows.append((title, reads, origin, repeat, (question,)))

    origin = ("abccab",)
    repeat = ("dadbba",)
    for left, right, question in (
        ("cdab", "abdc", "acdbad"),
        ("cadb", "dabc", "bbdcac"),
        ("cabd", "dacb", "adacbc"),
        ("acbd", "adbc", "dcbdba"),
    ):
        title = tuple(f"group symbols in priority {x}" for x in (left, right))
        reads = tuple(partial(_priority, x) for x in (left, right))
        rows.append((title, reads, origin, repeat, (question,)))

    origin = ("aa", "bc", "de")
    repeat = ("fg", "hi", "jj")
    for left, right, question in (
        ("FFF", "LLL", ("pl", "an", "et")),
        ("LLF", "FFL", ("sa", "dd", "le")),
        ("FLF", "LFL", ("br", "ic", "ky")),
        ("LFF", "FLL", ("go", "bl", "et")),
    ):
        title = tuple(f"reverse queue dispatch with modes {x}" for x in (left, right))
        reads = tuple(partial(_dispatch, x) for x in (left, right))
        rows.append((title, reads, origin, repeat, question))
    return tuple(rows)
