"""Post-hoc checks of empty answers. Does not fit or select any model."""

import json
import sys

from sgd_source import dataset
from verify_sgd import load_run, options


def diagnostics(root):
    rows, sample = dataset(root)
    result = {}
    for tag in ("06", "17"):
        d = load_run(tag, sample)
        w = d["proof"]["weights"]["full"]
        record = {
            "empty_over_dontcare": w[1] - w[2],
            "span_score_range_from_attention": 2 * sum(abs(w[i]) for i in (25, 30, 35)),
        }
        pos = 0
        for split in ("dev", "test"):
            for variant in (0, 1):
                total = empty = empty_gold = nonempty_success = all_success = (
                    changed
                ) = rev = 0
                for item in rows[split]:
                    dialog, y = item[variant], item[2]
                    pred = d["predictions"]
                    answer = pred["inside"][pos]
                    changed += sum(
                        x != z for x, z in zip(answer, pred["full"][pos], strict=True)
                    )
                    rev += sum(
                        x != z
                        for x, z in zip(answer, pred["reverse"][pos], strict=True)
                    )
                    total += len(answer)
                    empty += answer.count(0)
                    checks = []
                    for r, a in zip(options(dialog, y), answer, strict=True):
                        value = r.options[a][0]
                        assert (a == 0) == (not value)
                        checks.append(value in (r.expected or {""}))
                    fields = len(dialog.fields)
                    for i, turn in enumerate(y):
                        correct = all(checks[fields * i : fields * (i + 1)])
                        all_success += int(correct)
                        empty_gold += int(not any(turn))
                        nonempty_success += int(correct and any(turn))
                    pos += 1
                record[split + ("_v5" if variant else "")] = {
                    "n": total,
                    "empty": empty,
                    "changed_index": changed,
                    "reverse_index": rev,
                    "always_empty_hits": empty_gold,
                    "all_hits": all_success,
                    "nonempty_hits": nonempty_success,
                }
        assert pos == 48
        result[tag] = record
    return result


if __name__ == "__main__":
    print(json.dumps(diagnostics(sys.argv[1]), sort_keys=True, indent=2))
