"""Freeze raw predictions on both splits before looking at any outcome."""

import argparse
import json

import torch
from turn_data import dataset, stamp
from turn_neural import encode
from turn_pointer import pointers
from turn_state import evaluate, train_heads


def trial(training, held, tag):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    torch.manual_seed(476101001)
    dialogs = [d for d, _ in training] + [d for rows in held.values() for d in rows]
    views, layer, model = encode(tag, dialogs)
    runs, size = pointers(training, dialogs, views, layer)
    heads = train_heads(training, views, runs)
    j = len(training)
    outputs = {}
    for split, rows in held.items():
        outputs[split] = []
        for d in rows:
            outputs[split].append(evaluate(d, views[j], runs[j], heads))
            j += 1
    return {"tag": tag, "model": model, "bindings": size, "results": outputs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("size", choices=["06", "17"])
    args = parser.parse_args()
    data, report = dataset(args.root)
    held = {k: [d for d, _ in data[k]] for k in ("dev", "test")}
    result = trial(data["train"], held, args.size)
    result["sample"] = stamp(report)
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
