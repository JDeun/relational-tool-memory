"""R8491. Fetch exactly one extra receipt per quartet, only by expected gain."""

import sqlite3

import rtm_repair_memodayveto_data as data
from rtm_repair_memodaythird_store import collect


def evaluate(data, base):
    public = data.read(base)
    extra = collect(data.panel(public), public, *data.TEST, methods=1)
    return {
        "run": base + 1,
        "registration": data.REG,
        "sources": [data.PINS[base]],
        "sqlite": sqlite3.sqlite_version,
        "layout": "Only the expected gain allocation is queried. Other orders have -1.",
    }, {"extra": extra}


def report():
    return evaluate(data, 8490)


if __name__ == "__main__":
    data.io.save(data.file(8491, "extra"), *report())
