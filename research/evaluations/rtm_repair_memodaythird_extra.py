"""R8477. Query only rows chosen by each frozen allocation of the third receipt."""

import sqlite3

import rtm_repair_memodaythird_data as data
from rtm_repair_memodaythird_store import collect


def evaluate(data, base):
    public = data.read(base)
    extra = collect(data.panel(public), public, *data.TEST)
    return {
        "run": base + 1,
        "registration": data.REG,
        "sources": [data.PINS[base]],
        "sqlite": sqlite3.sqlite_version,
        "layout": "One extra SQLite receipt per four orders at the same time. Rows ordered by gain, uncertainty, rotation. Unselected rows are −1.",
    }, {"extra": extra}


def report():
    return evaluate(data, 8476)


if __name__ == "__main__":
    data.io.save(data.file(8477, "extra"), *report())
