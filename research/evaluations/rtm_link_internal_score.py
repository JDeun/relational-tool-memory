"""R1168. Compare a verified LM bit to all registered direct choices."""

import argparse
import json

import rtm_link_internal as internal
import rtm_link_score as score
import torch

test = internal.test


def report(model, lock):
    doc = test.b.fresh.read(internal.archive(model))
    assert test.digest(doc) == lock and doc == internal.prepare(model)
    old, rows = score.controls()
    prior = json.loads((test.root / f"rtm-autoresearch-1159-{model}.json").read_bytes())
    assert (
        prior["model"] == model
        and prior["direct"] == internal.study.data.previous.DIRECT
    )
    old["transfer"] = internal.study.data.previous.read(model, prior["forecast"])[model]
    result = score.comparisons(old, rows | {model: doc["row"]}, model, list(rows))
    for panel in ("pairs", "mixed"):
        expected = prior[panel]["rows"][model]["mean"]["table"]
        assert abs(result[panel]["mean"]["transfer"] - expected) < 1e-12
    return {
        "run": 1168,
        "forecast": lock,
        "direct": score.LOCK,
        "model": model,
        "sha256": doc["sha256"],
        "checks": doc["checks"],
        "trials": 15360,
        "newTargets": 0,
        "hardLoss": doc["row"]["hardLoss"],
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS, required=True)
    parser.add_argument("--digest", required=True)
    args = parser.parse_args()
    test.b.decoder.print_report(report(args.model, args.digest))
