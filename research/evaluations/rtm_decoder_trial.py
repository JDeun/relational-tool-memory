"""Independent validation of a hidden-only RTM decoder with one shared frozen-model pass."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_active_internal_memory as plan
import rtm_cross_backbone_evaluation as cross
import rtm_excursion_trial as excursion
import rtm_experience_trial as stream
import rtm_fresh_backbone_trial as fresh
import rtm_hidden_transfer as decoder
import rtm_internal_readout as hidden
import rtm_one_pair_trial as one
import rtm_product_revision_prospective as trial
import torch
from rtm_internal_readout import (
    load_runtime,
    model_arguments,
    print_report,
    sha256_file,
)
from safetensors.torch import load_file

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights

RUNS = (701, 702)
ADAPTIVE = (705, 706)
DURATION = (711, 712)
SHIFTED = (713, 714)
RELATED = (718, 719)
CROSSING = (720, 721)
DECODER = Path("research/models/rtm-r699-olmo-decoder.safetensors")
EXPECTED = "e15c171700d94abc23dab344397ba7c60f6861563d888dc8d926f4dce3a8682c"


def decode(rows, proof):
    assert sha256_file(DECODER) == proof["decoder"] == EXPECTED
    contexts = torch.tensor([row[0] for row in rows])
    raw = (
        torch.tensor(proof["states"], dtype=torch.float64)
        - torch.tensor(proof["baseline"], dtype=torch.float64)[contexts]
    )
    assert raw.shape == (2048, 16)
    return decoder.apply(raw, contexts, load_file(DECODER)).tolist()


@torch.inference_mode()
def infer(args):
    assert args.model == "olmo-1b"
    rows = stream.inputs(fresh.read(args.data)["cases"])
    runtime, bridge = load_runtime(args)
    public = json.loads(args.public.read_bytes())["public"]
    before = list(cross.ordinary_logits(runtime, public, 16, add_special_tokens=True))
    projection = torch.randn(runtime.hidden_size, hidden.WIDTH, generator=torch.Generator().manual_seed(hidden.SEED))
    projection = (projection / runtime.hidden_size**0.5).to(runtime.device)
    states = []

    def capture(_module, args):
        states.extend((args[0][:, -1].float() @ projection).cpu().tolist())

    with runtime.model.get_output_embeddings().register_forward_pre_hook(capture):
        anchors = [(ctx, [1 / 16] * 16, 0.5) for ctx in range(4)]
        base, _ = cross.scores(runtime, anchors, 16)
        logits, _ = cross.scores(runtime, rows, 16, bridge)
    assert len(states) == 4 + len(rows)
    coeff = json.loads(args.report.read_bytes())["tool"]["calibration"]["RTM"]
    after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
    ordinary = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    proof = {
        "model": args.model,
        "bridge": sha256_file(args.bridge),
        "inputs": digest(rows),
        "decoder": sha256_file(DECODER),
        "coeff": coeff,
        "ordinary": ordinary,
        "public": sha256_file(args.public),
        "report": sha256_file(args.report),
        "baseline": states[:4],
        "states": states[4:],
        "logits": logits,
        "base": base,
        "old": cross.probabilities(rows, logits, coeff),
        "off": cross.probabilities(rows, [base[ctx] for ctx, *_ in rows], coeff),
    }
    proof["on"] = decode(rows, proof)
    fresh.write(args.output, proof)
    print_report({"cases": len(proof["on"]), "decoder": proof["decoder"]})


def context_means(data):
    groups = fresh.read(data)["cohorts"]
    cases = [c for run in hidden.DEVELOPMENT for c in groups[str(run)]["cases"]]
    assert len(cases) == 3072
    return [float(np.mean([sum(c["masses"][1::2]) for c in cases if c["ctx"] == ctx])) for ctx in range(4)]


def verify(sealed, weights, runs=RUNS):
    data, proof = sealed["data"], sealed["proof"]
    computed = []
    assert set(data["groups"]) == set(map(str, runs))
    for run in runs:
        trial.select_fixture(run)
        computed.extend(excursion.derive(data["groups"][str(run)], weights))
    cases = data["cases"]
    keys = ("memory", "changeProbability")
    if runs[0] in excursion.STATE_TRIALS:
        keys += ("active", "previousActive")
    for row, original in zip(cases, computed, strict=True):
        for key in keys:
            np.testing.assert_allclose(row[key], original[key], rtol=1e-12, atol=1e-12)
        assert row["direct"].keys() == original["direct"].keys()
        assert all(abs(row["direct"][k] - v) <= 1e-12 for k, v in original["direct"].items())
        assert row | {k: original[k] for k in (*keys, "direct")} == original
    rows = stream.inputs(cases)
    assert proof["model"] == "olmo-1b" and proof["bridge"] == fresh.BRIDGES[674]["olmo-1b"][1]
    assert proof["inputs"] == digest(rows)
    predictions = {name: [c["direct"][name] for c in cases] for name in cases[0]["direct"]}
    predictions["context"] = [sealed["means"][ctx] for ctx, *_ in rows]
    old = cross.probabilities(rows, proof["logits"], proof["coeff"])
    off = cross.probabilities(rows, [proof["base"][ctx] for ctx, *_ in rows], proof["coeff"])
    for arm, expected in (("on", decode(rows, proof)), ("old", old), ("off", off)):
        assert len(proof[arm]) == 2048 and all(0 <= p <= 1 for p in proof[arm])
        np.testing.assert_allclose(proof[arm], expected, rtol=0, atol=1e-10)
        predictions[arm] = proof[arm]
    return predictions


def audit(archive, weights, runs=RUNS):
    candidate = "adaptive" if runs == ADAPTIVE else excursion.CANDIDATE
    if runs in (DURATION, SHIFTED):
        candidate = "duration"
    if runs in (RELATED, CROSSING):
        candidate = "partial"
    sealed, seal = archive["sealed"], archive["seal"]
    assert seal == digest(sealed)
    forecasts = verify(sealed, weights, runs)
    assert len(archive["outcomes"]) == 32
    reports = {}
    for index, run in enumerate(runs):
        chunk = slice(index * 1024, (index + 1) * 1024)
        cases = sealed["data"]["cases"][chunk]
        scopes = sealed["data"]["groups"][str(run)]
        scores = {key: values[chunk] for key, values in forecasts.items()}
        report = excursion.score(run, scopes, cases, archive["outcomes"], seal, scores)
        labels = [
            trial.verified_outcome(s["meta"], row, packet, seal, s["split"])
            for s in scopes
            for row, packet in zip(s["rows"], archive["outcomes"][s["meta"]["name"]], strict=True)
        ]
        novel = np.asarray([case["novel"] for case in cases])
        for arm in ("context", "old"):
            delta = (np.array(scores[arm]) - labels) ** 2 - (np.array(scores["on"]) - labels) ** 2
            report["comparisons"]["on"][arm] = one.comparison(delta, novel)
        report["mse"] = float(np.mean((np.array(scores["on"]) - scores[candidate]) ** 2))
        reports[str(run)] = report
    ordinary = sealed["proof"]["ordinary"]
    preserved = sum(v["cases"] for v in ordinary.values()) == 612 and all(
        v["maxLogitDelta"] == 0 for v in ordinary.values()
    )
    changed = reports[str(runs[0])]["comparisons"][excursion.CANDIDATE]["online"]
    stable = reports[str(runs[1])]["comparisons"][excursion.CANDIDATE]["online"]
    retained = (
        changed["pass"]
        and min(changed["sectionGains"][k] for k in ("during", "return")) >= 0
        and stable["gain"] >= -0.002
    )
    decision = {}
    if runs[0] in excursion.STATE_TRIALS:
        import rtm_duration_metrics

        decision.update(rtm_duration_metrics.evaluate(data=sealed["data"], reports=reports, runs=runs))
    if runs == ADAPTIVE:
        drift = reports["705"]["comparisons"][candidate]
        stationary = reports["706"]["comparisons"][candidate]
        decision["adaptivePass"] = (
            drift["online"]["pass"]
            and min(drift["online"]["sectionGains"][k] for k in ("during", "return")) >= 0
            and drift[excursion.CANDIDATE]["gain"] >= -0.0005
            and stationary["online"]["gain"] >= -0.0005
        )
    return {
        **decision,
        "runs": list(runs),
        "seal": seal,
        "retentionPass": retained,
        "releaseEligible": False,
        "readoutPass": preserved and all(report["comparisons"]["on"]["old"]["pass"] for report in reports.values()),
        "internalPass": preserved
        and all(report["comparisons"]["on"][c]["pass"] for report in reports.values() for c in (candidate, "context")),
        "approximationPass": all(report["mse"] <= 0.0005 for report in reports.values()),
        "ordinary": ordinary,
        "ordinaryPreserved": preserved,
        "conditions": reports,
    }


def main():
    parser = argparse.ArgumentParser()
    pair = parser.add_mutually_exclusive_group()
    pair.add_argument("--adaptive", action="store_true")
    pair.add_argument("--duration", action="store_true")
    pair.add_argument("--shifted", action="store_true")
    pair.add_argument("--related", action="store_true")
    pair.add_argument("--crossing", action="store_true")
    modes = parser.add_subparsers(dest="phase", required=True)
    gpu = modes.add_parser("infer")
    model_arguments(gpu)
    gpu.add_argument("--public", type=Path, required=True)
    for name in ("prepare", "seal", "outcomes", "audit"):
        cmd = modes.add_parser(name)
        if name != "prepare":
            cmd.add_argument("--data", required=True, type=Path)
        if name != "audit":
            cmd.add_argument("--output", required=True, type=Path)
        if name == "seal":
            cmd.add_argument("--proof", required=True, type=Path)
            cmd.add_argument("--development", required=True, type=Path)
        if name == "outcomes":
            cmd.add_argument("--published", required=True)
    args = parser.parse_args()
    runs = ADAPTIVE if args.adaptive else RUNS
    if args.duration or args.shifted:
        runs = DURATION if args.duration else SHIFTED
    if args.related or args.crossing:
        runs = RELATED if args.related else CROSSING
    torch.set_num_threads(1)
    weights = RevisionWeights.load(plan.WEIGHTS)
    if args.phase == "infer":
        infer(args)
    elif args.phase == "prepare":
        fresh.write(args.output, excursion.prepare(weights, runs))
    elif args.phase == "seal":
        sealed = {
            "data": fresh.read(args.data),
            "proof": fresh.read(args.proof),
            "means": context_means(args.development),
            "source": sha256_file(Path(__file__)),
            "development": sha256_file(args.development),
            "weights": weights.digest,
        }
        forecasts = verify(sealed, weights, runs)
        seal = digest(sealed)
        fresh.write(args.output, {"sealed": sealed, "seal": seal})
        print_report(
            {
                "runs": list(runs),
                "commitment": seal,
                "forecasts": digest(forecasts),
                "archive": sha256_file(args.output),
                "cases": len(sealed["data"]["cases"]),
            }
        )
    elif args.phase == "outcomes":
        archive = fresh.read(args.data)
        assert digest(archive["sealed"]) == archive["seal"] == args.published
        verify(archive["sealed"], weights, runs)
        fresh.write(args.output, archive | {"outcomes": excursion.outcomes(archive["sealed"], archive["seal"], runs)})
    else:
        print_report(audit(fresh.read(args.data), weights, runs))


if __name__ == "__main__":
    main()
