"""R9722. Confirm the projection gain on independent histories and language."""

import rtm_repair_memodayconfirmradius_data as m
from rtm_repair_memodayconfirmradius_seal import PREFIXES, sealed
from rtm_repair_memodaymatchedfit_score import assess, compare
from rtm_repair_memodayoddread_score import evaluate


def report():
    panel, bank, bundle = map(m.read, (9716, 9717, 9721))
    rows = []
    for j in (0, 2):
        base = assess(panel, bank, sealed(bundle, PREFIXES[j]))
        odd = evaluate(panel, bank, sealed(bundle, PREFIXES[j + 1]), base)
        rows.extend([base, odd])
    data = {
        p + k: v for p, row in zip(PREFIXES, rows, strict=True) for k, v in row.items()
    }
    data.update(compare(rows[2]["context"], rows[0]["context"]))
    return m.meta(
        9722,
        [9716, 9717, 9721],
        "Each prefix gives an independent 15-arm comparison. Each odd readout compares with its own original controls. Unprefixed cross rows compare matched versus original merged.",
        seed=946101,
    ), data


if __name__ == "__main__":
    m.io.save(m.file(9722, "score"), *report())
