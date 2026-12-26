"""R8696. Prepare old receipt snapshots before any timed queries."""

import rtm_repair_memodaycycle_data as data


def report():
    ep = data.prior.read(8689)
    return {
        "run": 8696,
        "registration": data.REG,
        "sources": [data.PINS[8689]],
        "layout": "Frozen readers and receipts. In the damaged snapshot only the historical day changes. No cached test features or current targets.",
    }, {**ep, "damaged": ep["histDates"].sum(-1) - ep["histDay"]}


if __name__ == "__main__":
    data.io.save(data.file(8696, "extra"), *report())
