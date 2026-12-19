"""Cross-fit the prior over version changes without fitting on a held outcome."""

import argparse
from pathlib import Path
from statistics import fmean

import rtm_active_internal_memory as plan
import rtm_fresh_backbone_trial as fresh
import rtm_product_revision_prospective as trial
import torch
from rtm_internal_readout import print_report

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights

FILES = {669: "669-product-evidence-gb10", 677: "677-fresh-tool-evidence-gb10", 679: "679-internal-readout-evidence"}
COUNTS = (0, 1, 2, 4, 8)
STRENGTHS = (1, 8, 32)


def histories(run):
    trial.select_fixture(run)
    archive = fresh.read(Path(f"research/results/rtm-autoresearch-{FILES[run]}.json.gz"))
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"]
    evidence = sealed if run == 669 else sealed["prepared"]["evidence"]
    assert run == evidence["run"] and len(evidence["scopes"]) == 16
    result = []
    for scope in evidence["scopes"]:
        meta, split = scope["meta"], scope["split"]
        history = trial.calibration_masks(meta, scope["events"], split, scope["group"])
        assert len(history) == 8
        examples = []
        for row, packet in zip(scope["rows"], archive["outcomes"][meta["name"]], strict=True):
            query, target = row["query"], row["target"]
            gate, route, states = trial.verified_pair(
                query["current"], meta, query["instance"], query["attempt"], trial.fixture.after, target
            )
            observed = trial.verified_outcome(meta, row, packet, archive["seal"], split)
            examples.append((gate, route, target, states, observed, query["attempt"]))
        assert len(examples) == 64
        result.append((history, examples))
    return result


def posteriors(weights, history, counts):
    base = weights.posterior(history)
    yield "original", base
    for strength in STRENGTHS:
        mass = base * (counts / weights.prior + strength)
        yield f"transfer{strength}", mass / mass.sum(-1, keepdim=True)


def generate(weights, cohorts, count):
    full = {
        run: torch.stack([weights.posterior(history) for history, _ in data]).sum(0) for run, data in cohorts.items()
    }
    for run, data in cohorts.items():
        counts = sum(full[k] for k in full if k != run)
        assert (counts.sum(-1) - 32).abs().max() < 1e-10
        for group, (history, examples) in enumerate(data):
            posterior = dict(posteriors(weights, history[:count], counts))
            for gate, route, target, states, label, attempt in examples:
                modes = {
                    name: weights.relations(prob, gate, route, target, states)[0].tolist()
                    for name, prob in posterior.items()
                }
                yield {
                    "run": run,
                    "group": group,
                    "ctx": 2 * route + target % 2,
                    "attempt": attempt,
                    "modes": modes,
                    "observed": label,
                }


def screen(weights, cohorts):
    reports = {}
    for count in COUNTS:
        rows = list(generate(weights, cohorts, count))
        assert len(rows) == 3072
        table = {}
        for name in rows[0]["modes"]:
            errors = [(plan.marginal(row["modes"][name]) - row["observed"]) ** 2 for row in rows]
            table[name] = {
                "brier": fmean(errors),
                "cohorts": {
                    str(k): fmean(e for e, row in zip(errors, rows, strict=True) if row["run"] == k) for k in FILES
                },
            }
        reports[str(count)] = table
    return {"run": 688, "casesPerCount": 3072, "priorSourceScopes": 32, "scores": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path)
    parser.add_argument("--count", type=int, choices=COUNTS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    weights = RevisionWeights.load(plan.WEIGHTS)
    cohorts = {run: histories(run) for run in FILES}
    if args.export:
        assert args.count in COUNTS
        features = [
            {k: v for k, v in row.items() if k != "observed"} for row in generate(weights, cohorts, args.count)
        ]
        fresh.write(args.export, {"count": args.count, "rows": features})
    else:
        print_report(screen(weights, cohorts))
