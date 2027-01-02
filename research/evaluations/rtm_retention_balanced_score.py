"""R974. Compare both training mixtures under the identical R973 checks."""

import json

import rtm_retention_balanced as balanced
import torch

prior, b, trial = balanced.previous, balanced.b, balanced.trial
DIGEST = "21e996c4cbe8801667d0e535f4e0cd369199cc564f185f9ce0a569b364b8bba6"


def report(
    path=balanced.path,
    digest=DIGEST,
    parent=prior.DIGEST,
    source_name="973-stability",
    run=974,
):
    data = b.fresh.read(path)
    assert (
        trial.trial.digest(data) == digest
        and data["previous"] == parent
        and data["run"] == run
    )
    source = trial.root / f"rtm-autoresearch-{source_name}.json"
    previous = json.loads(source.read_bytes())
    assert previous["inputs"] == parent
    dev = prior.paired(data)
    panels = prior.transfer(data)
    changes = {}
    for k, new in panels.items():
        old = previous["panels"][str(k)]
        assert old["brier"]["apply"] == new["brier"]["apply"]
        changes[k] = {n: new["regions"][n] - old["regions"][n] for n in old["regions"]}
        changes[k]["all"] = old["brier"]["history"] - new["brier"]["history"]
    return {
        "run": run,
        "newTargets": 0,
        "inputs": digest,
        "dev": dev,
        "panels": panels,
        ("vsChangeOnly" if run == 974 else "vsCauseLoss"): changes,
        "stableImproved": all(v["stable"] > 0 for v in changes.values()),
        "pass": dev["pass"] and all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
