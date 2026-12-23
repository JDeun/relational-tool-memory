"""R8737. Reuse the same immutable inputs, corrections and model parameters."""

import rtm_repair_memodayorder_data as data


def report():
    return {
        "run": 8737,
        "registration": data.REG,
        "sources": [data.PINS[8727]],
        "layout": "SQL source snapshots and training-only weights. No earlier predictions.",
    }, data.prior.read(8727)


if __name__ == "__main__":
    data.io.save(data.file(8737, "extra"), *report())
