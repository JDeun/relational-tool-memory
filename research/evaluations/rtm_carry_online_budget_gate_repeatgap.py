"""R5174. Contrast approval optimism, repeat transfer and transfer to a different trial."""

import argparse
import json
import sys
from pathlib import Path

import rtm_carry_online_budget_gate_splitselect as split
import torch

REG = "e2ae492271b548efec0ffd11d415a020580548e3"
LOCK = "d6746ee783d515a8d7836002b7f6422247de4930dbcc6dc8cc0787fcd6cef08a"
prev = split.prev
cross = prev.cross
basis = cross.basis
NAMES = ("parent", "detail", "reuse")
STAGES = ("chosen", "same", "other")


def decode(turn):
    rules = {
        k: (torch.tensor(x), torch.tensor(y, dtype=torch.float64))
        for k, (x, y) in turn["weights"].items()
    }
    mask = torch.zeros(216, dtype=torch.bool)
    mask[turn["reuse"]] = True
    rules["reuse"] = tuple(
        torch.where(mask, x, y)
        for x, y in zip(rules["detail"], rules["parent"], strict=True)
    )
    return torch.stack([prev.table(*rules[k]) for k in NAMES])


def score(parts, z):
    # Match the original uncompressed score for each held repeat.
    x = z.reshape(3, 24, 9, 5)
    return torch.stack(
        [torch.stack([4 * cross.witness.evaluate([p], v) for v in x]) for p in parts]
    )


def run(panels, expanded, a, mode, reference, data, main):
    source = "internal" if mode == "off" else mode
    records = []
    for i, entry in enumerate(data[mode]):
        train, valid, test = cross.split(*divmod(i, 2))
        assert entry["train"] == train and entry["test"] == test
        cuts = torch.tensor(reference[source][i]["cuts"], dtype=torch.float64)
        batches = [[g[j] for g in valid] for j in (0, 1)] + [test]
        assert sorted([i for group in train + batches for i in group]) == list(
            range(12)
        )
        groups = [cross.rows(panels, expanded, g, a, mode, cuts) for g in batches]
        for j, item in enumerate(entry["turns"]):
            fit = data[source][i]["turns"][j]
            assert (
                fit["calibration"] == batches[j] and fit["approval"] == batches[1 - j]
            )
            z = decode(fit)
            values = [score(groups[h], z) for h in (j, 1 - j, 2)]
            expected = torch.stack(
                [torch.tensor(item["scores"][n], dtype=z.dtype) for n in NAMES], 1
            )
            err = float((values[-1] - expected).abs().max())
            assert err < 1e-12
            means = torch.stack([v[:, :, main].mean((0, 2)) for v in values])
            if mode != "off":
                assert means[0, 2] >= means[0, 0] - 1e-12
            records.append(
                {
                    "scores": [v.tolist() for v in values],
                    "means": means.tolist(),
                    "error": err,
                }
            )
    assert len(records) == 12
    means = torch.tensor([r["means"] for r in records], dtype=torch.float64)
    delta = means[:, :, 1:] - means[:, :, :1]
    return {
        "records": records,
        "means": means.mean(0).tolist(),
        "gains": delta.mean(0).tolist(),
        "wins": (delta > 1e-14).sum(0).tolist(),
    }


@torch.no_grad()
def report(folder, path):
    src = basis.t.path("5170-gate-crossfit.json")
    assert basis.t.sha(path) == LOCK and basis.t.sha(src) == split.fraction.runtime.LOCK
    doc = json.loads(path.read_text())
    ref = json.loads(src.read_text())
    assert doc["registration"] == split.REG and doc["keys"] == ref["keys"]
    meta, panels, expanded = cross.load(folder)
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    results = {}
    for a, arm in enumerate(cross.ARMS):
        results[arm] = {}
        for mode in cross.MODES:
            results[arm][mode] = run(
                panels,
                expanded,
                a,
                mode,
                ref["results"][arm]["records"],
                doc["results"][arm]["records"],
                main,
            )
            print(arm, mode, file=sys.stderr, flush=True)
    return {
        "run": 5174,
        "registration": REG,
        "source": LOCK,
        "splits": split.fraction.runtime.LOCK,
        "stages": STAGES,
        "names": NAMES,
        "keys": doc["keys"],
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument(
        "--input", type=Path, default=basis.t.path("5173-gate-splitselect.json")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder, args.input), sort_keys=True, allow_nan=False))
