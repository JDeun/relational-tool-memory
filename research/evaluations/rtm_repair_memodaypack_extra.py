"""R8594. Transfer only order data and first-seed frozen weights."""

import rtm_repair_memodaypack_data as data


def report():
    src = data.prior.read(8585)
    out = {
        k: src[k] for k in ("test_sku", "test_archive", "test_observed", "test_offers")
    }
    for name in data.MODELS:
        p = name + "_"
        out[p + "rank"] = src[p + "learned"][0, 0]
        out[p + "linearF"] = src[p + "s0_linearF_v"]
        out[p + "internal"] = src[p + "s0_internal_v"]
        out[p + "finalMean"] = src[p + "finalMean"]
    return {
        "run": 8594,
        "registration": data.REG,
        "sources": [data.PINS[8585], data.PINS[8593]],
        "seed": 851811,
        "layout": "Frozen 2-view variants with identical receipt data per request.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8594, "extra"), *report())
