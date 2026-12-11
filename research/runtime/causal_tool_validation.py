import csv
from itertools import product
import json
from random import Random
import sqlite3

from learned_relation_proposals import table


TOOLS = ("json-decoder", "csv-reader", "sqlite-foreign-keys")


def specimen(tool, damaged):
    if tool == "json-decoder":
        return '"left\nright"' if damaged else '"leftright"'
    if tool == "csv-reader":
        return '"left' if damaged else '"left"'
    assert tool == "sqlite-foreign-keys"
    return 1, 2 if damaged else 1


def reject(tool, strict, artifact):
    if tool == "json-decoder":
        try:
            json.loads(artifact, strict=bool(strict))
        except json.JSONDecodeError:
            return 1
    elif tool == "csv-reader":
        try:
            next(csv.reader([artifact], strict=bool(strict)))
        except csv.Error:
            return 1
    else:
        assert tool == "sqlite-foreign-keys"
        connection = sqlite3.connect(":memory:")
        try:
            connection.execute("PRAGMA foreign_keys = ON" if strict else "PRAGMA foreign_keys = OFF")
            connection.execute("CREATE TABLE parent (key INTEGER PRIMARY KEY)")
            connection.execute("CREATE TABLE child (key INTEGER REFERENCES parent(key))")
            parent, child = artifact
            connection.execute("INSERT INTO parent VALUES (?)", (parent,))
            connection.execute("INSERT INTO child VALUES (?)", (child,))
        except sqlite3.IntegrityError:
            return 1
        finally:
            connection.close()
    return 0


def validate(tool, strict, damaged):
    return reject(tool, strict, specimen(tool, damaged))


def configured_world(tool, seed, aliases):
    rows, truths, blocked = table(7, aliases, "and", Random(seed), lambda _rule, _bits: 0)
    anchor = blocked[0]

    def reader(rule, bits):
        strict, = (index for index in rule[1] if index != anchor)
        return validate(tool, bits[strict], bits[anchor])

    observed = [(bits, reader(truths[0], bits)) for bits, _ in rows]
    assert all(reader(truths[-1], bits) == expected for bits, expected in observed)
    return observed, truths, blocked, reader


def worlds():
    for tool, rotation in product(TOOLS, range(4)):
        name = f"{tool}/{rotation}"
        observed, truths, blocked, reader = configured_world(tool, f"rtm/185/held/{name}", 2)
        yield name, tool, "and", observed, truths, blocked, reader
