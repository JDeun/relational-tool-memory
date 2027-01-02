"""Read CPython library files as opaque bytes and test preset dictionaries.

Sources are from CPython, distributed under the PSF license. Only positions
and measurements need to leave the machine. No source module is loaded for
its corpus contents.
"""

import hashlib
import sysconfig
import zlib
from pathlib import Path

_GROUPS = {
    "a": (
        "argparse.py",
        "ast.py",
        "inspect.py",
        "pydoc.py",
        "dis.py",
        "traceback.py",
        "dataclasses.py",
    ),
    "b": (
        "tarfile.py",
        "zipfile/__init__.py",
        "pickle.py",
        "threading.py",
        "subprocess.py",
        "shutil.py",
        "pathlib/_local.py",
    ),
    "c": (
        "urllib/request.py",
        "http/client.py",
        "http/server.py",
        "email/_header_value_parser.py",
        "email/message.py",
        "http/cookies.py",
    ),
    "d": (
        "_pydecimal.py",
        "statistics.py",
        "_pydatetime.py",
        "fractions.py",
        "calendar.py",
    ),
}
_SPANS = ((1024, 1152), (1152, 1184), (1184, 1376), (1536, 2048))


def _files():
    root = Path(sysconfig.get_path("stdlib"))
    for group, names in _GROUPS.items():
        for name in names:
            yield group, name, (root / name).read_bytes()


def catalogue():
    """Retain the first eligible block for each suffix across all splits."""
    output = {group: [] for group in _GROUPS}
    seen = set()
    for group, name, payload in _files():
        for offset in range(1024, len(payload) - 2048 + 1, 2048):
            block = payload[offset : offset + 2048]
            # A duplicate of the whole block necessarily repeats its suffix.
            suffix = block[1536:]
            if suffix in seen:
                continue
            seen.add(suffix)
            output[group].append({"name": name, "offset": offset, "block": block})
    return output


def manifests():
    """Identify the exact local CPython corpus independently of block selection."""
    return {
        name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for _, name, data in _files()
    }


def _stream_size(data, strategy, dictionary=None):
    extra = {} if dictionary is None else {"zdict": dictionary}
    encoder = zlib.compressobj(level=6, wbits=15, strategy=strategy, **extra)
    stream = encoder.compress(data) + encoder.flush()
    decoder = zlib.decompressobj(wbits=15, **extra)
    restored = decoder.decompress(stream) + decoder.flush()
    if (
        restored != data
        or not decoder.eof
        or decoder.unused_data
        or decoder.unconsumed_tail
    ):
        raise ValueError("Stream failed round-trip verification")
    return len(stream)


def measurements(block, active=True):
    """Return four savings in bytes, including the full zlib wrappers.

    Each observation is an independent stream. Positive savings mean that
    the preset dictionary reduced wire size before dictionary transfer cost.
    """
    if not isinstance(block, bytes) or len(block) != 2048:
        raise ValueError("Expected exactly 2048 bytes")
    strategy = zlib.Z_DEFAULT_STRATEGY if active else zlib.Z_HUFFMAN_ONLY
    prefix = block[:1024]
    return [
        _stream_size(block[first:last], strategy)
        - _stream_size(block[first:last], strategy, prefix)
        for first, last in _SPANS
    ]
