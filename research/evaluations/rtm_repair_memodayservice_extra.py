"""R8981. Freeze the scoring parameters only. No trees or saved probabilities."""

import rtm_repair_memodayalignment_data as prev
import rtm_repair_memodayservice_data as data


def report():
    frozen = {
        k: v
        for k, v in prev.read(8974).items()
        if k.startswith("full_") or k == "coefficient"
    }
    return {
        "run": 8981,
        "registration": data.REG,
        "sources": [data.PINS[8974]],
        "layout": "Frozen full relationship net parameters and signed agreement coefficient.",
    }, frozen


if __name__ == "__main__":
    data.io.save(data.file(8981, "extra"), *report())
