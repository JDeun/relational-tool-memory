import json
import sys

import torch

from m4_fit_torch import projected_fit
from rtm_forward import read_batch


def run(data, stage):
    constants, shapes = data["constants"], data["shapes"]
    results = []
    for case in data["cases"]:
        p = torch.tensor(case["params"], dtype=torch.float64)
        kind = case["kind"]
        mask = [1, 0] if case["arm"] == "episodic" else None
        if stage == "read":
            with torch.no_grad():
                results.append([read_batch(p, [data["query"]], row["rows"], kind, row.get("structure"), constants, shapes,
                                           memory_mask=mask)["p"][0].tolist() for row in case["banks"]])
            continue

        counts = [p.new_tensor(row, dtype=p.dtype) for row in data["counts"]]
        total = sum(float(count.sum()) for count in counts)
        assert total == 3072

        def loss(weights):
            terms = []
            for row, count in zip(case["banks"], counts, strict=True):
                predictions = read_batch(weights, data["queries"], row["rows"], kind, row.get("structure"),
                                         constants, shapes, memory_mask=mask)["p"]
                terms.append(-(count * predictions.log()).sum())
            return torch.stack(terms).sum() / total + constants["l2"] * weights.square().mean() / 2

        results.append(projected_fit(p, case["cost"], case["cap"], loss))
    return results


if __name__ == "__main__":
    assert sys.argv[1:] in (["fit"], ["read"])
    torch.set_num_threads(4)
    print(json.dumps(run(json.load(sys.stdin), sys.argv[1]), allow_nan=False))
