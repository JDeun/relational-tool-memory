from base64 import b64decode
from binascii import Error as BinaryError, unhexlify
from configparser import ConfigParser, DuplicateOptionError
from itertools import product
import json
from random import Random
import tomllib

from rtm_model.memory import Observation


CAPABILITIES = ("literal control character", "duplicate entry", "non-alphabet character", "invalid encoded byte")


def descriptor(capability, a, b, malformed):
    return tuple(int(i == capability) for i in range(4)) + (a, b, malformed)


QUERIES = tuple(descriptor(*values) for values in product(range(4), (0, 1), (0, 1), (0, 1)))


def capability(row):
    return row[:4].index(1)


def distinct_pairs(items):
    values = dict(items)
    if len(values) != len(items):
        raise ValueError("duplicate field")
    return values


def native_result(row, strict, marker, target):
    kind = capability(row)
    malformed = row[-1]
    try:
        if kind == 0 and not target:
            json.loads(f'"{marker}'+ ("\x01" if malformed else "-") +'end"', strict=strict)
        elif kind == 0:
            middle = ("\x01" if strict else "\\u0001") if malformed else "-"
            tomllib.loads(f'message="{marker}{middle}end"')
        elif kind == 1 and not target:
            ConfigParser(strict=strict).read_string(f"[entry]\nitem={marker}\n" + "item=again\n" * malformed)
        elif kind == 1:
            data = json.dumps({"item": marker})
            if malformed:
                data = data[:-1] + ', "item":"again"}'
            json.loads(data, object_pairs_hook=distinct_pairs if strict else None)
        elif kind == 2 and not target:
            b64decode(b"YQ==" + (b"!" if malformed else b""), validate=strict)
        elif kind == 2:
            data = marker.encode().hex() + (" " if malformed else "")
            unhexlify(data) if strict else bytes.fromhex(data)
        else:
            data = marker.encode() + (b"\xff" if malformed else b"ok")
            data.decode("ascii" if target else "utf-8", errors="strict" if strict else "replace")
    except (ValueError, BinaryError, DuplicateOptionError):
        return 1
    return 0


class World:
    def __init__(self, split, number):
        rng = Random(f"rtm/207/{split}/{number}")
        self.defaults = [rng.randrange(2) for _ in CAPABILITIES]
        self.effects = [rng.randrange(2) for _ in range(2)]
        contrasts = [descriptor(kind, 1, 0, 1) for kind in rng.sample(range(4), 2)]
        contrasts += [descriptor(kind, 0, 1, 1) for kind in rng.sample(range(4), 2)]
        support = [descriptor(kind, 0, 0, 1) for kind in range(4)] + contrasts
        support += [descriptor(kind, 1, 1, 0) for kind in rng.sample(range(4), 2)]
        rng.shuffle(support)
        self.observations = [Observation(f"execution-{i:02d}", f"capture-{i:02d}", x, self.result(x, f"source-{i}"))
                             for i, x in enumerate(support)]

    def result(self, row, marker, target=False):
        a, b = row[4:6]
        strict = self.defaults[capability(row)] ^ (a & self.effects[0]) ^ (b & self.effects[1])
        return native_result(row, bool(strict), marker, target)

    def labels(self, *, target):
        return [self.result(row, f"evaluation-{i}", target) for i, row in enumerate(QUERIES)]
