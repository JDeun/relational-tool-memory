"""Assess the contribution of the language prior at fixed RTM and probe budgets."""

import argparse
from pathlib import Path

import rtm_active_internal_memory as plan
import rtm_fresh_backbone_trial as fresh
import torch
from rtm_cross_backbone_evaluation import Runtime, chunks, verify_checkpoint
from rtm_internal_readout import print_report

from rtm_model.revision_evidence import digest

LARGE = ("olmo3-7b", "gemma-12b")


@torch.inference_mode()
def semantic(runtime, texts):
    scores = {}
    for batch in chunks(texts, 16):
        prompts = [
            f"{text} Is the request eligible?\n{order}\nAnswer:"
            for text in batch
            for order in ("A. No\nB. Yes", "A. Yes\nB. No")
        ]
        values = runtime.odds(runtime.batch(prompts)).view(-1, 2)
        scores.update(zip(batch, ((values[:, 0] - values[:, 1]) / 2).tolist(), strict=True))
    return scores


def extract(args):
    model, revision = verify_checkpoint(args.model, args.checkpoint)
    runtime = Runtime(args.checkpoint, "cuda", precise_tool_head=True)
    result = {"model": args.model, "repo": model, "revision": revision, "groups": []}
    for path in args.data:
        cases = fresh.read(path)["cases"]
        texts = sorted({item["text"] for case in cases for item in case["options"]})
        result["groups"].append({"inputs": digest(cases), "semantic": semantic(runtime, texts)})
    fresh.write(args.output, result)
    print_report({"model": model, "texts": [len(v["semantic"]) for v in result["groups"]]})


def compare(cases, proof, sources):
    expected = {}
    accuracy = {}
    rewards = [
        [
            plan.gain(p, *map(plan.marginal, pair)) * plan.permitted(case, item["point"])
            for item, p, pair in plan.options(case)
        ]
        for case in cases
    ]
    for name, semantic_logits in sources.items():
        assert set(semantic_logits) == {item["text"] for case in cases for item in case["options"]}
        hits = [
            (semantic_logits[item["text"]] > 0) == plan.permitted(case, item["point"])
            for case in cases
            for item in case["options"]
        ]
        accuracy[name] = {"correct": sum(hits), "count": len(hits)}
        menus = list(plan.evaluate_options(cases, proof | {"semantic": semantic_logits}))
        for key in menus[0][0]:
            picks = [max(range(3), key=lambda i: row[i][key]) for row in menus]
            gain = sum(r[i] for r, i in zip(rewards, picks, strict=True)) / len(cases)
            expected[key.replace("qwen-2b", name)] = gain
    expected["rule"] = sum(map(max, rewards)) / len(cases)
    return {"accuracy": accuracy, "expectedReduction": expected}


def screen(args):
    weights = plan.RevisionWeights.load(plan.WEIGHTS)
    dev = plan.development(weights)
    archive = fresh.read(args.data)
    assert digest(archive["sealed"]) == archive["seal"]
    policies = archive["sealed"]["policies"]
    assert digest(policies) == archive["sealed"]["policySeal"]
    large = [fresh.read(path) for path in args.large]
    assert sorted(item["model"] for item in large) == sorted(LARGE)
    results = []
    for number, (run, cases, proofs) in enumerate(
        ((679, dev, list(map(fresh.read, args.development))), (685, policies["data"]["cases"], policies["proofs"]))
    ):
        plan.trial.select_fixture(run)
        table = {p["model"]: p["semantic"] for p in proofs}
        for larger in large:
            group = larger["groups"][number]
            assert group["inputs"] == digest(cases)
            table[larger["model"]] = group["semantic"]
        (reader,) = [p for p in proofs if p["model"] == "qwen-2b"]
        results.append(compare(cases, reader, table))
    dev_scores, test_scores = [item["expectedReduction"] for item in results]
    selected = {}
    for family in ("internal", "external"):
        keys = [k for k in dev_scores if f"/{family}/" in k]
        name = min(keys, key=lambda k: (-dev_scores[k], k))
        selected[family] = {"key": name, "development": dev_scores[name], "transfer": test_scores[name]}
    print_report(
        {
            "run": 686,
            "development": results[0],
            "transfer": results[1],
            "selected": selected,
            "semanticProof": {item["model"]: digest(item) for item in large},
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(required=True)
    command = modes.add_parser("extract")
    command.add_argument("--model", choices=LARGE, required=True)
    command.add_argument("--checkpoint", type=Path, required=True)
    command.add_argument("--data", type=Path, nargs="+", required=True)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(run=extract)
    command = modes.add_parser("screen")
    command.add_argument("--development", type=Path, nargs=2, required=True)
    command.add_argument("--large", type=Path, nargs=2, required=True)
    command.add_argument("--data", type=Path, required=True)
    command.set_defaults(run=screen)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.run(args)
