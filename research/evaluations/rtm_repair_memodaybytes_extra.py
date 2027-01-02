"""R8727. Original snapshots for the worker-local in-memory SQL transactions."""

import rtm_repair_memodaybytes_data as data


def report():
    import rtm_repair_memodaydefer_data as prior

    return {
        "run": 8727,
        "registration": data.REG,
        "sources": [data.PINS[8720]],
        "layout": "No timing results, reference answers or test targets.",
    }, prior.read(8720)


if __name__ == "__main__":
    data.io.save(data.file(8727, "extra"), *report())
