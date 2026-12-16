"""Seal incumbent and proposed RTM forecasts before new provider outcomes exist."""

import argparse
import gzip
import json
import os
from hashlib import file_digest
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import rtm_active_approval_structure as experiment
import rtm_product_revision_prospective as trial
import torch
from rtm_cross_backbone_evaluation import (
    QwenBridge,
    Runtime,
    probabilities,
    scores,
    tool_metrics,
    verify_checkpoint,
)
from safetensors.torch import load_file

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights
from rtm_service.ledger import canonical

RUN = 674
BRIDGES = {
    674: {
        "qwen-2b": (672, "8135fc2cc5d5fe4ae1516cf300cc50123f525d2668e77fdb76e90533f68ff548"),
        "gemma-e2b": (672, "7c26ea36057040c4873a0d3801f84ebbea28a1deab2a42c12f154a67f7594f04"),
        "olmo-1b": (675, "a728f3d173e58ea4ae86f431d99c042ffe16217046594a56b97e3d38ff334840"),
    },
    677: {
        "qwen-4b": (675, "ae545cc6a67b7ccb85e56a766849667c664c2929de97e9612fe3faf5f12a4e64"),
        "gemma-e4b": (675, "65d7f3c5298eedbed4928cb9395c3178246feb2d5ff7e861d0fb2824303b34e5"),
        "olmo3-7b": (675, "8cf8932cb903bf9b7528cb008923930ad4ffbaf16b27ace792153bbf226e399f"),
        "gemma-12b": (675, "4d2800ba51883cf97c48d397b5a0caf998edbda74a37248c1ab2020cb15883e3"),
    },
}


def read(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def write(path, data):
    with path.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as stream:
            stream.write(canonical(data).encode())
        raw.flush()
        os.fsync(raw.fileno())


def signed_cases(prepared, weights):
    assert prepared["run"] == trial.fixture.run and prepared["bundleSha256"] == weights.digest
    keys = [(split, group) for split in trial.SPLITS for group in range(len(experiment.PANELS))]
    cases = []
    for (split, group), entry in zip(keys, prepared["scopes"], strict=True):
        meta, rows = (entry[k] for k in ("meta", "rows"))
        assert (entry["split"], entry["group"], meta["name"]) == (split, group, trial.scope_name(split, group))
        assert len(entry["events"]) == 8 and len(rows) == experiment.HELD_PER_SCOPE
        evidence = trial.calibration_masks(meta, entry["events"], split, group)
        posterior, reset = weights.posterior(evidence), trial.end_only(evidence)
        first = experiment.CALIBRATION_CASES + group * experiment.HELD_PER_SCOPE
        for episode, row in zip(range(first, first + experiment.HELD_PER_SCOPE), rows, strict=True):
            assert row["episode"] == episode
            controls, delta = trial.audit_forecast(row, meta, split, group, weights, posterior, reset)
            assert all(abs(controls[name] - row["scores"][name]) <= 1e-12 for name in controls)
            query, target = row["query"], row["target"]
            gate, route, states = trial.verified_pair(query["current"], meta, query["instance"], query["attempt"],
                                                     trial.fixture.after, target)
            masses = weights.relations(posterior, gate, route, target, states)[0].tolist()
            tool = trial.fixture.tools[experiment.coordinates(episode)[3] - 3]
            cases.append({"scope": meta["name"], "split": split, "tool": tool, "attempt": query["attempt"],
                          "novel": experiment.PANELS[group].startswith("novel/"), "ctx": 2 * route + target % 2,
                          "masses": masses, "controls": controls, "predicted": delta is not None})
    assert len(cases) == len({case["attempt"] for case in cases}) == 1024
    return cases


def prepare(args, weights):
    with TemporaryDirectory(prefix="rtm-fresh-tool-") as directory:
        evidence = trial.prepare(args, weights, Path(directory), startup_timeout=args.startup_timeout)
    cases = signed_cases(evidence, weights)
    write(args.output, {"evidence": evidence, "cases": cases, "seal": digest(evidence)})
    print(digest(evidence), len(cases), flush=True)


def check_evidence(prepared, weights):
    assert prepared["seal"] == digest(prepared["evidence"])
    # The seal binds the recorded values. Recomputing them can vary with the CPU math library.
    for recorded, computed in zip(prepared["cases"], signed_cases(prepared["evidence"], weights), strict=True):
        assert recorded | {"masses": computed["masses"], "controls": computed["controls"]} == computed
        assert recorded["controls"].keys() == computed["controls"].keys()
        assert all(isclose(recorded["controls"][name], value, rel_tol=0, abs_tol=1e-12)
                   for name, value in computed["controls"].items())
        assert all(isclose(old, new, rel_tol=0, abs_tol=1e-12)
                   for old, new in zip(recorded["masses"], computed["masses"], strict=True))


def predict(args, weights):
    prepared = read(args.inputs)
    check_evidence(prepared, weights)
    source = json.loads(args.report.read_bytes())
    repo, revision = verify_checkpoint(args.model, args.checkpoint)
    with args.bridge.open("rb") as file:
        bridge_sha = file_digest(file, "sha256").hexdigest()
    registered_run, registered_bridge = BRIDGES[args.cohort][args.model]
    assert source["run"] == registered_run and (source["model"], source["revision"]) == (repo, revision)
    assert bridge_sha == registered_bridge == source["adaptation"]["sha256"]
    assert source["adaptation"]["preciseToolHead"] and source["signedSeal"] != prepared["seal"]
    torch.set_num_threads(4)
    runtime = Runtime(args.checkpoint, args.device, precise_tool_head=True)
    assert source["adaptation"]["layer"] == runtime.layer_path and source["adaptation"]["hiddenSize"] == runtime.hidden_size
    bridge = QwenBridge(runtime.layer_path, hidden_size=runtime.hidden_size).to(runtime.device)
    bridge.load_state_dict(load_file(args.bridge), strict=True)
    bridge.eval().requires_grad_(False)
    eligible = [case for case in prepared["cases"] if case["predicted"]]
    rows = [(case["ctx"], case["masses"], .5) for case in eligible]
    logits, _ = scores(runtime, rows, source["adaptation"]["batchSize"], bridge)
    values = iter(probabilities(rows, logits, source["tool"]["calibration"]["RTM"]))
    forecasts = {case["attempt"]: next(values) if case["predicted"] else None for case in prepared["cases"]}
    with Path(__file__).open("rb") as file:
        predictor = file_digest(file, "sha256").hexdigest()
    write(args.output, {"model": args.model, "bridgeSha256": bridge_sha, "forecastInputs": prepared["seal"],
                        "sourceReportSha256": digest(source), "revision": revision, "predictorSha256": predictor,
                        "forecasts": forecasts})


def freeze(args, weights):
    prepared = read(args.inputs)
    check_evidence(prepared, weights)
    candidates = sorted((read(path) for path in args.forecasts), key=lambda value: value["model"])
    registered = BRIDGES[args.cohort]
    assert [candidate["model"] for candidate in candidates] == sorted(registered)
    attempts = {case["attempt"]: case["predicted"] for case in prepared["cases"]}
    for candidate in candidates:
        assert registered[candidate["model"]][1] is not None
        assert candidate["bridgeSha256"] == registered[candidate["model"]][1]
        assert candidate["forecastInputs"] == prepared["seal"]
        assert candidate["forecasts"].keys() == attempts.keys()
        for attempt, value in candidate["forecasts"].items():
            assert 0 <= value <= 1 if attempts[attempt] else value is None
    content = {"prepared": prepared, "candidates": candidates}
    seal = digest(content)
    write(args.output, {"sealed": content, "seal": seal})
    print(seal, flush=True)


def outcome(args, weights):
    sealed = read(args.inputs)
    assert sealed["seal"] == args.published_seal == digest(sealed["sealed"])
    prepared = sealed["sealed"]["prepared"]
    check_evidence(prepared, weights)
    scopes = prepared["evidence"]["scopes"]
    observed = trial.outcomes_for(scopes, sealed["seal"])
    write(args.output, sealed | {"outcomes": observed})


def audit(args, weights):
    archive = read(args.inputs)
    sealed, seal = archive["sealed"], archive["seal"]
    assert digest(sealed) == seal
    prepared, candidates = (sealed[k] for k in ("prepared", "candidates"))
    check_evidence(prepared, weights)
    cases = prepared["cases"]
    truth = {}
    for entry in prepared["evidence"]["scopes"]:
        name, meta = entry["meta"]["name"], entry["meta"]
        for row, packet in zip(entry["rows"], archive["outcomes"][name], strict=True):
            truth[row["query"]["attempt"]] = trial.verified_outcome(meta, row, packet, seal, entry["split"])
    assert set(truth) == {case["attempt"] for case in cases}
    cases = [case | {"observed": truth[case["attempt"]]} for case in cases]
    common = {"releasedQwen": [case["controls"]["qwenJoint"] for case in cases],
              "empirical": [case["controls"]["sameHistoryDirect"] for case in cases],
              "structural": [case["controls"]["inferredDirect"] for case in cases],
              "exactLearned": [sum(case["masses"][1::2]) for case in cases]}
    coverage = sum(case["predicted"] for case in cases)
    scores_by_model = {}
    for candidate in candidates:
        forecasts = candidate["forecasts"]
        values = [forecasts[case["attempt"]] for case in cases]
        estimates = [.5 if value is None else value for value in values]
        summary = tool_metrics(cases, common | {"RTM": estimates})
        summary["coverage"] = coverage
        summary["passesPredictiveGate"] &= coverage == len(cases)
        summary["incumbentNoninferiority005"] = summary["compared"]["releasedQwen"]["interval"][0] >= -.005
        scores_by_model[candidate["model"]] = summary
    incumbent = tool_metrics(cases, common | {"RTM": common["releasedQwen"]})
    incumbent["coverage"] = coverage
    incumbent["passesPredictiveGate"] &= coverage == len(cases)
    print(json.dumps({"run": args.cohort, "seal": seal, "scopes": len(prepared["evidence"]["scopes"]), "cases": len(cases),
                      "release": prepared["evidence"]["release"], "scores": scores_by_model, "incumbent": incumbent},
                     sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-weights", type=Path, required=True)
    parser.add_argument("--cohort", type=int, choices=BRIDGES, default=RUN)
    modes = parser.add_subparsers(dest="phase", required=True)
    first = modes.add_parser("prepare")
    first.add_argument("--checkpoint", type=Path, required=True)
    first.add_argument("--weights", type=Path, required=True)
    first.add_argument("--release", required=True)
    first.add_argument("--output", type=Path, required=True)
    first.add_argument("--startup-timeout", type=float, default=300)
    first.set_defaults(run=prepare, reuse_prefix=True)
    model = modes.add_parser("predict")
    for option in ("inputs", "checkpoint", "bridge", "report", "output"):
        model.add_argument(f"--{option}", type=Path, required=True)
    model.add_argument("--model", choices=sorted({name for cohort in BRIDGES.values() for name in cohort}), required=True)
    model.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    model.set_defaults(run=predict)
    seal = modes.add_parser("freeze")
    seal.add_argument("--inputs", type=Path, required=True)
    seal.add_argument("--forecasts", type=Path, nargs="+", required=True)
    seal.add_argument("--output", type=Path, required=True)
    seal.set_defaults(run=freeze)
    final = modes.add_parser("outcome")
    final.add_argument("--inputs", type=Path, required=True)
    final.add_argument("--published-seal", required=True)
    final.add_argument("--output", type=Path, required=True)
    final.set_defaults(run=outcome)
    review = modes.add_parser("audit")
    review.add_argument("--inputs", type=Path, required=True)
    review.set_defaults(run=audit)
    options = parser.parse_args()
    trial.select_fixture(options.cohort)
    options.run(options, RevisionWeights.load(options.revision_weights))
