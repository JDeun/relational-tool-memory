"""Compare posterior distillation with the matched grouped-memory controls."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import mean

import rtm_grouped_memory_training as base
import torch
from safetensors.torch import load_file, save_file

RUN = 523
HOLD = "rtm/523/native-held"


def training():
    descriptors, outcomes, grouped, isolated, targets, loss_weights, groups, histogram = base.training()
    for number in range(base.SCOPED_TRAIN_CASES):
        kind, mask, hidden, _, _ = base.world_policy(base.TRAIN, number)
        counts = histogram[kind].double() + .5
        counts[mask] -= 1
        support = [base.row_for(kind, i, cell, defect, group, provenance, int(bool(defect and mask & (1 << cell))))
                   for i, (cell, defect, group, provenance) in enumerate(base.layout(base.TRAIN, number, hidden))]
        probability, = base.probabilities(counts.tolist(), support, ((hidden, 1),))
        targets[number, base.QUERIES.index(base.context(kind, hidden, 1))] = probability
    return (descriptors, outcomes, grouped, isolated, targets, loss_weights, groups), histogram


def summarize(rows, legacy):
    internal = base.summarize(rows, legacy)
    heldout = internal["panels"]["all"]
    candidates = heldout["unseen"]
    gains = {name: value["brier"] - candidates["distilled"]["brier"] for name, value in candidates.items() if name != "distilled"}
    regressions = {name: heldout[name]["distilled"]["brier"] - heldout[name]["grouped"]["brier"]
                   for name in ("seenContext", "normal")}
    regressions.update({name: result["arms"]["distilled"]["brier"] - result["arms"]["grouped"]["brier"]
                        for name, result in legacy.items()})
    paired = {}
    for alternative in ("grouped", "empirical"):
        margin = [base.score([row["predictions"][alternative][0]], row["labels"][:1])["brier"]
                  - base.score([row["predictions"]["distilled"][0]], row["labels"][:1])["brier"] for row in rows]
        paired[alternative] = {"mean": mean(margin), "interval": base.confidence_interval(margin)}
    keep = (gains["grouped"] >= .01 and gains["empirical"] >= -.005
            and candidates["distilled"]["coverage"] >= .95 and max(regressions.values()) <= .02)
    return {"panels": internal["panels"], "unseenGains": gains, "regressions": regressions, "paired": paired,
            "researchKeep": keep, "correctionsChanged": internal["correctionsChanged"]}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--release", required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    path = args.weights_dir / "distilled.safetensors"
    metadata = args.weights_dir / "training.json"
    if args.train:
        examples, histogram = training()
        model, log = base.train("distilled", examples, args.device)
        args.weights_dir.mkdir(parents=True, exist_ok=True)
        save_file(model.state_dict(), path)
        log = {"run": RUN, "release": args.release, "device": args.device, "seed": base.SEED,
               "teacherHistogram": histogram.tolist(), "distilled": {**log, "sha256": base.digest(path)}}
        metadata.write_text(json.dumps(log, indent=2, sort_keys=True) + "\n")
        print(json.dumps(log, sort_keys=True))
        return
    if args.controls is None:
        parser.error("Evaluation requires the fixed R522 controls.")
    prior = json.loads((args.controls / "training.json").read_text())
    log = json.loads(metadata.read_text())
    histogram = torch.tensor(log["teacherHistogram"])
    assert log["teacherHistogram"] == prior["histogram"] and base.digest(path) == log["distilled"]["sha256"]
    models = {"distilled": base.RelationMemory().eval().requires_grad_(False)}
    models["distilled"].load_state_dict(load_file(path))
    frozen = Path(__file__).resolve().parents[1] / "models/rtm-persistent-sparse.safetensors"
    for name in (*base.ARMS, "frozen"):
        artifact = args.controls / f"{name}.safetensors" if name != "frozen" else frozen
        if name != "frozen":
            assert base.digest(artifact) == prior["runs"][name]["sha256"]
        model = base.IndependentWriter() if name == "individual" else base.RelationMemory()
        model.load_state_dict(load_file(artifact))
        models[name] = model.eval().requires_grad_(False)
    if args.audit:
        result = json.loads(args.audit.read_text())
        assert result["release"] == args.release and result["training"] == log and result["controls"] == prior
        assert result["frozenWeights"] == base.digest(frozen)
        print(json.dumps(base.audit(result, models, histogram, split=HOLD, run=RUN, arm="distilled", summarize_result=summarize)))
        return
    with (base.http_tool(partial(base.resolve, HOLD), published=base.API, endpoint=base.ROUTE, structured=True) as http,
          base.mcp_tool(base.__file__, arguments=(HOLD,), structured=True) as mcp):
        rows, frozen_predictions = base.collect(models, histogram, {"openapi": http, "mcp": mcp}, HOLD, 256,
                                                correction_arm="distilled")
    compared = {name: models[name] for name in ("distilled", "grouped", "frozen")}
    legacy = {"legacyDense": base.legacy_evaluate(compared, f"{HOLD}/legacy-dense", 96, target=True),
              "legacySparse": base.legacy_evaluate(compared, f"{HOLD}/legacy-sparse", 96, target=True,
                                                   select_support=base.sparse_support)}
    result = {"run": RUN, "release": args.release, "training": log, "controls": prior, "frozenWeights": base.digest(frozen),
              "predictionSeal": frozen_predictions, "legacy": legacy, "summary": summarize(rows, legacy), "rows": rows}
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))


if __name__ == "__main__":
    main()
