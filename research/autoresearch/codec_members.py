import gzip
import zlib


def member(stream):
    reader = zlib.decompressobj(31)
    try:
        reader.decompress(stream)
    except zlib.error:
        return False, b""
    return reader.eof, reader.unused_data


def full_gzip(stream, original):
    try:
        return gzip.decompress(stream) == original
    except (zlib.error, EOFError, gzip.BadGzipFile):
        return False
