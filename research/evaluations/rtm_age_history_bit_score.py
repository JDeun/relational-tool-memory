"""R1159. Compare linked evidence bits at fixed cost and matching order."""

import argparse
import json

import numpy as np
import rtm_age_history_bit as bit
import torch

test = bit.test
DIRECT = "5de957f35f886a148e6dda8ada1b1a40c54c8dcc9aa557326c2e2ae3e0b594da"


def read(model, lock):
    doc = test.b.fresh.read(bit.archive(model))
    assert test.digest(doc) == lock and doc == bit.prepare(model)
    return doc["entries"]


def report(model, lock):
    table = read(None, DIRECT) | read(model, lock)
    previous = json.loads((test.root / "rtm-autoresearch-1157-swap.json").read_bytes())
    assert previous["choices"] == bit.base.LOCK
    panels = {}
    for axis, panel in enumerate(("pairs", "mixed")):
        hits = {}
        rows = {}
        for k, v in table.items():
            scores = {
                method: np.asarray(
                    [
                        (np.asarray(row[method]) * bit.swap.MASK).sum(1).mean()
                        for row in v["blocks"]
                    ]
                ).reshape(32, 4)
                for method in ("table", "bit", "rotated")
            }
            ids = (np.arange(32) % 2) ^ axis
            selected = {
                m: s[np.arange(32)[:, None], ids[:, None] * 2 + np.arange(2)].mean(1)
                for m, s in scores.items()
            }
            hits[k] = selected["table"]
            rows[k] = {
                "flipped": v["flipped"][axis],
                "mean": {m: float(a.mean()) for m, a in selected.items()},
                "byOrder": hits[k].tolist(),
            }
        for method in ("table", "bit"):
            assert (
                abs(rows["off"]["mean"][method] - previous[panel]["hit"][method])
                < 1e-12
            )
        best = max((k for k in table if k != model), key=lambda n: hits[n].mean())
        win = int((hits[model] - hits["off"] > 1e-12).sum())
        delta = float((hits[model] - hits[best]).mean())
        panels[panel] = {
            "rows": rows,
            "best": best,
            "gain": delta,
            "winsOff": win,
            "pass": delta >= 0.02 and win >= 24,
        }
    return {
        "run": 1159,
        "model": model,
        "direct": DIRECT,
        "forecast": lock,
        "newTargets": 0,
        "scoredTargets": 0,
        "pass": all(k["pass"] for k in panels.values()),
        **panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS, required=True)
    parser.add_argument("--digest", required=True)
    args = parser.parse_args()
    test.b.decoder.print_report(report(args.model, args.digest))
