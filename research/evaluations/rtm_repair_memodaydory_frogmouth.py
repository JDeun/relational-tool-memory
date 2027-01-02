"""FROGMOUTH. Independent replication of unlabeled convention adaptation."""

import json

import rtm_repair_memodaydory_wattleeye as w
import torch

SEEDS = range(5102301, 5102325)
REFERENCES = ("old", "equal")


def summarize(parts):
    block = w.b.combine(parts)
    for name, item in block.items():
        rows = [part[name] for part in parts]
        item["keep_mean"] = item["keep_sum"] / len(rows)
        item["identification_rate"] = item["identified"] / len(rows)
        item["by_world"] = [[v["keep_sum"], v["correct"], v["price"]] for v in rows]
        item["by_wiring"] = [
            {field: v[field] for field in ("identified", "fixed", "lost")} for v in rows
        ]
        for v in rows:
            assert v["old"]["delta"] == v["fixed"] - v["lost"]
        for ref in REFERENCES:
            stats = item[ref]
            stats["min_leave_one_out"] = stats["delta"] - stats["best_delta"]
    return block


def passes(n, swap, mixed):
    return all(
        rows[f"record_{n}"]["net"] > rows[ref]["net"]
        for rows in (swap, mixed)
        for ref in REFERENCES
    )


def study():
    records = {"keep": [], "swap": []}
    for seed in SEEDS:
        axes, frame, table, base = w.train(seed)
        for flip, label in ((False, "keep"), (True, "swap")):
            obs, probe, (test, ask, truth) = w.setup(axes, base, flip)
            pred = w.predictions(obs, probe, test, ask, frame, table, flip)
            rows = w.score(pred, truth, flip)
            assert rows["record_0"] == rows["blind_0"] == rows["sample_0"]
            assert all(rows[f"blind_{n}"] == rows["blind_0"] for n in w.LENGTHS)
            records[label].append(rows)

    summary = {k: summarize(parts) for k, parts in records.items()}
    # Each wiring contributes both conditions. The mixture is a weighted
    # expectation, never a third independent set of observations.
    mixed = {
        name: {
            field: (3 * summary["keep"][name][field] + summary["swap"][name][field]) / 4
            for field in (
                "correct",
                "pairs",
                "price",
                "net",
                "all_net",
                "identified",
                "identification_rate",
                "fixed",
                "lost",
            )
        }
        for name in summary["keep"]
    }
    return {
        "seeds": list(SEEDS),
        "test_tools_per_condition": 512 * len(SEEDS),
        "summary": summary,
        "mixture": mixed,
        "record_pass": passes(256, summary["swap"], mixed),
        "record_pass_64": passes(64, summary["swap"], mixed),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
