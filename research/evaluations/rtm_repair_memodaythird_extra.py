"""R8477. Query only rows chosen by each frozen allocation of the third receipt."""

import sqlite3

import rtm_repair_memodaythird_data as data
from rtm_repair_memodaythird_store import collect


def report():
    public = data.read(8476)
    extra = collect(data.panel(public), public, *data.TEST)
    return {
        "run": 8477,
        "registration": data.REG,
        "sources": [data.PINS[8476]],
        "sqlite": sqlite3.sqlite_version,
        "layout": "One extra SQLite receipt per four orders at the same time. Rows ordered by gain, uncertainty, rotation. Unselected rows are −1.",
    }, {"extra": extra}


if __name__ == "__main__":
    data.io.save(data.file(8477, "extra"), *report())
