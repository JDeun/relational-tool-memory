"""R8392. Fresh public delivery histories for frozen-model replication."""

import sqlite3

import rtm_repair_memomatrix_data as data

io, PINS, MODELS = data.io, data.PINS, data.MODELS
REG = "ed59cb4a42569b9582782f56fd29768afe52aa9b"
NAMES = ("data", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8392, 8398) or label != NAMES[n - 8392]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayhold-{label}.json"


def read(n):
    if n not in range(8392, 8398):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8392]), PINS[n])


def report():
    import rtm_repair_memodaypair_data as base
    from rtm_repair_memodaypair_plan import plan

    source = base.read(8383)
    a, h = data.public(839202, 4096)
    first, second = base._tree(plan, a, h)
    return {
        "run": 8392,
        "registration": REG,
        "sources": [PINS[8383]],
        "seeds": [839202],
        "sqlite": sqlite3.sqlite_version,
        "layout": (
            "4096 new public supplier profiles and archived histories. First "
            "probe and second probe for each possible first day. Reuse only "
            "the R8383 prompts and general controls. No current account labels."
        ),
    }, {
        "a": a,
        "h": h,
        "first": first,
        "second": second,
        "prompts": source["prompts"],
        "general": source["general"],
    }


if __name__ == "__main__":
    io.save(file(8392, "data"), *report())
