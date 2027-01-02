"""R995. Remove rounding errors normal to the probability simplex before projection."""

import numpy as np
import rtm_cause_imitation_score as prior
import torch

task = prior.task
PATH = task.ROOT / "rtm-autoresearch-995-forecasts.json.gz"


def diagnostics(doc):
    old = task.b.fresh.read(task.PATH)
    assert task.trial.digest(old) == prior.DIGEST
    data = {}
    for name, v in doc["models"].items():
        earlier = old["models"][name]
        rows = []
        for a, c in zip(earlier["stats"], v["stats"], strict=True):
            assert a["held"] == c["held"]
            rows.append(
                {
                    "panel": c["held"],
                    "rank": c["rank"],
                    "originalRank": a["rank"],
                    "before": float(np.abs(a["matrix"]).max()),
                    "after": float(np.abs(c["matrix"]).max()),
                    "explained": c["explained"],
                    "shift": c["explained"] - a["explained"],
                }
            )
        data[name] = rows
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = task.build(normalize=True)
    print(task.trial.digest(doc))
    for model, rows in diagnostics(doc).items():
        print(model, [(v["rank"], v["after"], v["shift"]) for v in rows])
    task.b.fresh.write(PATH, doc)
