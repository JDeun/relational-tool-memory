"""R8905. Keep the original 64 choices and frozen thresholds."""

import rtm_repair_memodaytwoslot_data as data
import rtm_repair_memodayvalve_data as study


def report():
    ep = study.read(8895)
    return {
        "run": 8905,
        "registration": data.REG,
        "sources": [data.PINS[8895]],
        "layout": "Original source choices and old-domain thresholds unchanged.",
    }, {k: ep[k] for k in ("choice", "median")}


if __name__ == "__main__":
    data.io.save(data.file(8905, "extra"), *report())
