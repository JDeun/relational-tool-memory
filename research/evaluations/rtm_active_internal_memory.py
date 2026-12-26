"""One-shot intervention planning with the internal and marginal RTM readers."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import rtm_fresh_backbone_trial as fresh
import rtm_product_revision_prospective as trial
import torch
from rtm_cross_backbone_evaluation import (
    chunks,
    ordinary_logits,
    ordinary_metrics,
    probabilities,
    scores,
)
from rtm_internal_readout import (
    load_runtime,
    model_arguments,
    print_report,
    sha256_file,
)
from rtm_probe_conditions import condition

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import MINIMUM_CONFIDENCE, RevisionWeights

WEIGHTS = Path("research/models/rtm-paired-revision.safetensors")
DEV = Path("research/results/rtm-autoresearch-679-internal-readout-evidence.json.gz")
MODELS = ("olmo-1b", "qwen-2b")
TEMPERATURES = (0.5, 1.0, 2.0)


def distribution(masses, index, outcome):
    selected = [v if (i >> index) & 1 == outcome else 0.0 for i, v in enumerate(masses)]
    total = sum(selected)
    assert 0 < total < 1
    return [v / total for v in selected]


def gain(p, left, right):
    return p * (1 - p) * (right - left) ** 2


def marginal(values):
    return sum(values[1::2])


def options(case):
    for bit, item in enumerate(case["options"], 1):
        masses = case["masses"]
        p = sum(x for i, x in enumerate(masses) if i & (1 << bit))
        conditional = [distribution(masses, bit, result) for result in range(2)]
        yield item, p, conditional


def make_cases(scopes, weights):
    cases = []
    keys = [(s, g) for s in trial.SPLITS for g in range(len(trial.experiment.PANELS))]
    for (split, group), scope in zip(keys, scopes, strict=True):
        meta = scope["meta"]
        assert (scope["split"], scope["group"], meta["name"]) == (split, group, trial.scope_name(split, group))
        evidence = trial.calibration_masks(meta, scope["events"], split, group)
        assert len(evidence) == 8
        posterior = weights.posterior(evidence)
        first = trial.experiment.CALIBRATION_CASES + group * trial.experiment.HELD_PER_SCOPE
        for episode, row in enumerate(scope["rows"], first):
            target = row["target"]
            assert episode == row["episode"] and target in range(4)
            instance = digest([trial.domain(split), meta["name"], episode])
            nonce = digest([trial.domain(split), meta["name"], "survey", episode])
            gate, route, _ = trial.verified_pair(row["survey"], meta, instance, nonce, trial.fixture.after, target)
            assert gate & (1 << target)
            masses = weights.relations(posterior, gate, route, target, ((0, 0), (0, 0)))[0].tolist()
            tool = trial.fixture.tools[trial.experiment.coordinates(episode)[3] - 3]
            menu = [
                {"point": i, "text": condition(trial.fixture.run, split, episode, i)[0]}
                for i in range(4)
                if i != target
            ]
            cases.append(
                {
                    "split": split,
                    "scope": meta["name"],
                    "episode": episode,
                    "tool": tool,
                    "target": target,
                    "novel": trial.experiment.PANELS[group].startswith("novel/"),
                    "gate": gate,
                    "route": route,
                    "ctx": 2 * route + target % 2,
                    "options": menu,
                    "masses": masses,
                    "eligible": bool((posterior.amax(-1) >= MINIMUM_CONFIDENCE).all()),
                }
            )
    assert len(cases) == 1024
    return cases


def development(weights):
    trial.select_fixture(679)
    tape = fresh.read(DEV)
    assert digest(tape["sealed"]) == tape["seal"]
    return make_cases(tape["sealed"]["prepared"]["evidence"]["scopes"], weights)


@torch.inference_mode()
def infer(args):
    data = fresh.read(args.data)
    cases = data["cases"]
    runtime, bridge = load_runtime(args)
    public = json.loads(args.public.read_bytes())["public"]
    before = list(ordinary_logits(runtime, public, 16, add_special_tokens=True))
    texts = sorted({item["text"] for case in cases for item in case["options"]})
    semantic = {}
    for batch in chunks(texts, 16):
        prompts = [
            f"{text} Is the request eligible?\n{order}\nAnswer:"
            for text in batch
            for order in ("A. No\nB. Yes", "A. Yes\nB. No")
        ]
        values = runtime.odds(runtime.batch(prompts)).view(-1, 2)
        semantic.update(zip(batch, ((values[:, 0] - values[:, 1]) / 2).tolist(), strict=True))
    inputs = [(case["ctx"], vector, 0.5) for case in cases for _, _, pair in options(case) for vector in pair]
    # Reuse identical conditional states, independent of case identity and prompt.
    keys = [(ctx, tuple(vector), label) for ctx, vector, label in inputs]
    distinct = list(dict.fromkeys(keys))
    logits, _ = scores(runtime, distinct, 16, bridge)
    coefficients = json.loads(args.report.read_bytes())["tool"]["calibration"]["RTM"]
    lookup = dict(zip(distinct, probabilities(distinct, logits, coefficients), strict=True))
    after = ordinary_logits(runtime, public, 16, add_special_tokens=True)
    ordinary = ordinary_metrics(runtime, zip(before, after, strict=True))
    proof = {
        "model": args.model,
        "bridge": sha256_file(args.bridge),
        "inputs": digest(cases),
        "semantic": semantic,
        "predictions": [lookup[key] for key in keys],
        "distinct": len(distinct),
        "ordinary": ordinary,
        "public": sha256_file(args.public),
        "calibration": coefficients,
    }
    fresh.write(args.output, proof)
    print_report({"model": args.model, "states": len(distinct), "texts": len(texts), "ordinary": ordinary})


def evaluate_options(cases, proof):
    name = proof["model"]
    assert proof["inputs"] == digest(cases) and proof["bridge"] == fresh.BRIDGES[674][name][1]
    assert len(proof["predictions"]) == len(cases) * 6
    values = iter(proof["predictions"])
    for case in cases:
        menu = []
        for item, p, conditional in options(case):
            internal = (next(values), next(values))
            assert all(0 <= x <= 1 for x in internal)
            direct = gain(p, *map(marginal, conditional))
            model = gain(p, *internal)
            logit = proof["semantic"][item["text"]]
            row = {"direct": direct}
            for temp in TEMPERATURES:
                chance = float(torch.sigmoid(torch.tensor(logit / temp, dtype=torch.float64)))
                row[f"{name}/internal/{temp}"] = chance * model
                row[f"{name}/external/{temp}"] = chance * direct
            menu.append(row)
        yield menu


def permitted(case, point):
    return condition(trial.fixture.run, case["split"], case["episode"], point)[1]


def choices(cases, proofs, *, reference=False):
    assert sorted(p["model"] for p in proofs) == list(MODELS)
    result = []
    for case, *menus in zip(cases, *(evaluate_options(cases, p) for p in proofs), strict=True):
        combined = [a | b for a, b in zip(*menus, strict=True)]
        if reference:
            for option, score in zip(case["options"], combined, strict=True):
                score["rule"] = score["direct"] * permitted(case, option["point"])
        result.append({arm: max(range(3), key=lambda i: combined[i][arm]) for arm in combined[0]})
    return result


def screen(cases, proofs):
    decisions = choices(cases, proofs, reference=True)
    values = []
    for case in cases:
        values.append(
            [gain(p, *map(marginal, pair)) * permitted(case, item["point"]) for item, p, pair in options(case)]
        )
    means = {name: fmean(v[d[name]] for v, d in zip(values, decisions, strict=True)) for name in decisions[0]}

    def best(family):
        return min((key for key in means if family in key), key=lambda key: (-means[key], key))

    return {
        "run": 684,
        "expectedReduction": means,
        "internal": best("/internal/"),
        "external": best("/external/"),
        "initialBrier": fmean(marginal(c["masses"]) * (1 - marginal(c["masses"])) for c in cases),
        "inputs": digest(cases),
        "models": {p["model"]: digest(p) for p in proofs},
    }


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="action", required=True)
    gen = modes.add_parser("dev")
    gen.add_argument("--output", required=True, type=Path)
    read = modes.add_parser("infer")
    model_arguments(read)
    read.add_argument("--public", required=True, type=Path)
    evaluate = modes.add_parser("screen")
    evaluate.add_argument("--proofs", nargs=2, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    weights = RevisionWeights.load(WEIGHTS)
    if args.action == "infer":
        infer(args)
    elif args.action == "dev":
        fresh.write(args.output, {"cases": development(weights)})
    elif args.action == "screen":
        print_report(screen(development(weights), list(map(fresh.read, args.proofs))))


if __name__ == "__main__":
    main()
