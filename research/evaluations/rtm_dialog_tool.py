"""Fresh local decoder sessions. Queries reveal only per-call text outputs."""

import codecs
import io
from collections.abc import Iterable
from itertools import product

CODECS = (
    "utf-8",
    "utf-16-le",
    "utf-16-be",
    "cp949",
    "shift_jis",
    "gbk",
    "big5",
    "cp1252",
)
WORLDS = tuple(product(CODECS, ("replace", "ignore"), (False, True)))
PREFIX = b"\r"
TARGETS = (
    bytes.fromhex("0a 41 81 40 c3 a9 0d 42"),
    bytes.fromhex("80 f0 9f 93 9a 0d 0a 5a ff"),
)

World = tuple[str, str, bool]


def new(world: World) -> io.IncrementalNewlineDecoder:
    name, errors, translate = world
    decoder = codecs.getincrementaldecoder(name)(errors=errors)
    return io.IncrementalNewlineDecoder(decoder, translate)


def query(
    world: World, prefix: bytes, chunks: Iterable[bytes], final: bool = False
) -> tuple[str, ...]:
    """Replay prefix once, then observe one output per chunk (including empties).

    No call is appended on behalf of the caller. In particular an empty list
    never flushes the prefix. To flush explicitly, append b"" and set final.
    """
    if not isinstance(prefix, bytes) or isinstance(chunks, (bytes, bytearray)):
        raise TypeError("Expected a bytes prefix and a sequence of bytes chunks")
    session = new(world)
    transcript = [session.decode(prefix, final=False)]
    stream = tuple(chunks)
    for i, chunk in enumerate(stream):
        if not isinstance(chunk, bytes):
            raise TypeError("Expected bytes chunks")
        transcript.append(session.decode(chunk, final=final and i == len(stream) - 1))
    return tuple(transcript)


def _points(outputs):
    return [list(map(ord, text)) for text in outputs]


def witnesses():
    """Mechanism checks outside the trial. The BOM codec is a control only."""
    utf8 = ("utf-8", "replace", True)
    sig = ("utf-8-sig", "replace", True)
    four = [
        query((name, "replace", convert), b"\xef\xbb", [b"\xbf\rX"])
        for name in ("utf-8", "utf-8-sig")
        for convert in (False, True)
    ]
    # Check finite continuations from identical ASCII histories. This
    # comparison does not certify equivalence for arbitrary continuations.
    tails = (
        (b"",),
        (b"\r", b"\n"),
        (b"\xef\xbb", b"\xbf"),
        (b"\xed", b"\x95\x9c"),
        (b"\xff",),
    )
    same = [
        query(utf8, b"X", tail, final=True) == query(sig, b"X", tail, final=True)
        for tail in tails
    ]
    return {
        "bom_newline": {
            "codepoints": [_points(outputs) for outputs in four],
            "prefix_classes": len({outputs[0] for outputs in four}),
            "response_classes": len({outputs[1] for outputs in four}),
        },
        "sig_partial_final": {
            data.hex(): _points(query(sig, b"", [data], final=True))
            for data in (b"\xef", b"\xef\xbb")
        },
        "ascii_continuations": {"count": len(same), "same": sum(same)},
        "translated_pending_cr": {
            key: [_points(query(utf8, past, [test])) for past in (b"", PREFIX)]
            for key, test in (("lf", b"\n"), ("x", b"X"))
        },
    }
