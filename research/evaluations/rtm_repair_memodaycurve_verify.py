"""R8622. Independently replay all cutoffs by updating only affected pairs."""

import numpy as np
import rtm_repair_memodaycurve_data as data
from rtm_repair_memodaycurve_scan import scan
from rtm_repair_memodaygain_text import bank as gain
from rtm_repair_memodaystop_text import bank as stop


def gates(table):
    out = []
    for row in table:
        low = row[0] <= 153
        # Strict 2 percent loss excludes differences of 492/24576 or 246/12288.
        retain = low and row[1] >= table[-1, 1] - 491 and row[2] >= table[-1, 2] - 245
        win = retain and all(
            row[1] - row[q] >= 492 and row[2] - row[q + 1] >= 246 for q in (3, 5)
        )
        out.append([low, retain, win])
    return np.asarray(out, dtype=bool)


def report():
    score = data.read(8621)
    cuts = score["cuts"]
    combined = set()
    flags = []
    local = []
    for d, (n, bank) in enumerate(((8604, gain), (8618, stop))):
        ref = data.source(n)
        text = data.source(n - 4)["prompts"]
        ids = {x: i for i, x in enumerate(bank())}
        key = [ids[x] for x in text]
        peer = np.array([key.index(i + 2 if i % 4 < 2 else i - 2) for i in key])
        pairs = data.source(n - 3)["test"]
        target = pairs.T[np.array([int(k % 4 in (1, 2)) for k in key])]
        scores = data.source(n + 1)
        np.testing.assert_array_equal(target, scores["target"])
        for j in range(2):
            p = ref["prediction"][j]
            value = ref["utility"][j, :, 0, :, 0]
            thresholds, main = scan(value, p[:, 1] == target, p[:, 16] == target, peer)
            combined.update(thresholds[:-1])
            before = np.where(
                (ref["single"][j, :, 2] >= 0)[..., None], pairs[:, 0], pairs[:, 1]
            )
            _, linear = scan(value, before == target, p[:, 17] == target, peer)
            _, direct = scan(value, p[:, 22] == target, p[:, 22] == target, peer)
            own = np.column_stack([main, linear[:, 1:], direct[:, 1:]])
            lookup = np.searchsorted(-thresholds[:-1], -cuts, side="left")
            table = own[lookup]
            np.testing.assert_array_equal(table, score["counts"][d, j])
            flags.append(gates(table))
            local.append(gates(own).sum(0))
            den = np.array([24576, 12288])
            # Endpoints and controls actually evaluated in the two original studies.
            i = -1 if not d else int(score["atThirty"])
            for k, arm in enumerate((0, 20, 22)):
                np.testing.assert_array_equal(
                    table[i, 1 + 2 * k : 3 + 2 * k],
                    np.rint(scores["rate"][j, :, arm] * den),
                )
            np.testing.assert_array_equal(
                table[-1, 1:3], np.rint(scores["rate"][j, :, 24 if d else 0] * den)
            )
            np.testing.assert_array_equal(
                table[0, 1:3], np.rint(scores["rate"][j, :, 1] * den)
            )
    np.testing.assert_array_equal(cuts[:-1], sorted(combined, reverse=True))
    assert cuts[-1] == np.nextafter(min(combined), -np.inf)
    assert int(score["atThirty"]) == sum(x > 0.3 for x in combined)
    states = np.stack(flags).reshape(2, 2, len(cuts), 3)
    np.testing.assert_array_equal(states, score["feasible"])
    joint = states.all((0, 1))
    np.testing.assert_array_equal(joint, score["joint"])
    return {
        "run": 8622,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (8600, 8601, 8604, 8605, 8614, 8615, 8618, 8619, 8621)
        ],
        "layout": "Independent event updates for all paired and individual hits. Local counts include each distinct mask once. Joint counts include each common decision region once.",
    }, {
        "local": np.array(local).reshape(2, 2, 3),
        "shared": joint.sum(0),
        "summary": states[:, :, int(score["atThirty"])],
        "anyShared": joint.any(0),
    }


if __name__ == "__main__":
    data.io.save(data.file(8622, "verify"), *report())
