"""R8608. Extract only first-seed coefficients and SQL inputs for timed readers."""

import rtm_repair_memodayjoule_data as data


def report():
    src = data.prior.read(8601)
    out = {
        k: src[k] for k in ("test_sku", "test_archive", "test_observed", "test_offers")
    }
    for name in data.MODELS:
        p = name + "_"
        for key in (
            "finalMean",
            "s0_linearF_v",
            "s0_internal_v",
            "single_s0_internal_v",
            "single_s0_linearF_v",
            "single_mean_h",
            "single_mean_final",
            "gain_center",
            "gain_direct",
            "gain_intercept",
            "gain_ridgeMean",
            "gain_ridge",
        ):
            out[p + key] = src[p + key]
        out[p + "rank"] = src[p + "learned"][0, 0]
        for key in ("gain_weight", "gain_bias"):
            out[p + key] = src[p + key][0]
    return {
        "run": 8608,
        "registration": data.REG,
        "sources": [data.PINS[8601], data.PINS[8607]],
        "seed": 851811,
        "layout": "First-seed coefficients frozen at R8601, no test labels or cached predictions.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8608, "extra"), *report())
