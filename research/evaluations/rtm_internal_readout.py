"""Compare frozen-model RTM readouts against exact and learned direct forecasts."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import rtm_fresh_backbone_trial as fresh
import rtm_product_revision_prospective as trial
import torch
from rtm_cross_backbone_evaluation import (
    QwenBridge,
    Runtime,
    chunks,
    ordinary_logits,
    ordinary_metrics,
    tensors,
    tool_metrics,
    verify_checkpoint,
)
from safetensors.torch import load_file, save_file
from torch import nn

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights

DEVELOPMENT = (669, 674, 677)
PROSPECTIVE = 679
MODELS = ("qwen-2b", "olmo-1b")
SEED = 67801
UPDATES = 200
WIDTH = 16
SHARED = 23


def sha256_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def shared_inputs(cases):
    values = [[*case["masses"], *(case["controls"][name] for name in ("inferredDirect", "sameHistoryDirect", "resetDirect")),
               *(float(case["ctx"] == ctx) for ctx in range(4))] for case in cases]
    features = torch.tensor(values, dtype=torch.float32)
    assert features.shape == (len(cases), SHARED) and torch.isfinite(features).all()
    anchor = features[:, 1:16:2].sum(-1).clamp(1e-6, 1 - 1e-6).logit()
    return features, anchor


class Readout(nn.Module):
    def __init__(self, width, nonlinear):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.score = (nn.Sequential(nn.Linear(width, WIDTH), nn.Tanh(), nn.Linear(WIDTH, 1))
                      if nonlinear else nn.Linear(width, 1))
        final = self.score[-1] if nonlinear else self.score
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, features, anchor):
        normalized = ((features - self.center) / self.scale).clamp(-8, 8)
        return (anchor + self.score(normalized).squeeze(-1).tanh()).sigmoid()


def fit_readout(features, anchor, observed, nonlinear):
    torch.manual_seed(SEED)
    readout = Readout(features.shape[1], nonlinear)
    readout.center.copy_(features.mean(0))
    readout.scale.copy_(features.std(0, unbiased=False).clamp_min(1e-4))
    optimizer = torch.optim.Adam(readout.parameters(), lr=.01)
    for _ in range(UPDATES):
        optimizer.zero_grad(set_to_none=True)
        probability = readout(features, anchor)
        loss = (probability - observed).square().mean()
        loss += .002 * sum(parameter.square().mean() for parameter in readout.parameters())
        loss.backward()
        optimizer.step()
    return readout.eval().requires_grad_(False)


def load_runtime(args):
    source = json.loads(args.report.read_bytes())
    repo, revision = verify_checkpoint(args.model, args.checkpoint)
    run, known_sha = fresh.BRIDGES[674][args.model]
    assert (source["run"], source["model"], source["revision"]) == (run, repo, revision)
    assert sha256_file(args.bridge) == known_sha == source["adaptation"]["sha256"]
    runtime = Runtime(args.checkpoint, args.device, precise_tool_head=True)
    assert runtime.layer_path == source["adaptation"]["layer"]
    bridge = QwenBridge(runtime.layer_path, hidden_size=runtime.hidden_size).to(runtime.device)
    bridge.load_state_dict(load_file(args.bridge), strict=True)
    del source
    return runtime, bridge.eval().requires_grad_(False)


@torch.inference_mode()
def hidden_features(runtime, bridge, cases, *, readout=None):
    generator = torch.Generator().manual_seed(SEED)
    projection = torch.randn(runtime.hidden_size, WIDTH, generator=generator, dtype=torch.float32)
    projection = (projection / runtime.hidden_size**.5).to(runtime.device)
    extracted, without = [], []
    context_examples = {case["ctx"]: case for case in cases}
    active_output = extracted
    features, anchor = None, None

    def capture(_module, args):
        hidden = args[0][:, -1].float() @ projection
        if readout is None:
            active_output.extend(hidden.cpu().tolist())
        else:
            joined = torch.cat((features, hidden), -1)
            active_output.extend(readout(joined, anchor).cpu().tolist())

    with runtime.model.get_output_embeddings().register_forward_pre_hook(capture):
        if readout is None:
            active_output = without
            contexts = sorted(context_examples)
            inputs, _, _ = tensors(runtime, [(ctx, context_examples[ctx]["masses"], .5) for ctx in contexts])
            runtime.odds(inputs)
            without = dict(zip(contexts, without, strict=True))
            active_output = extracted
        for part in chunks(cases, 16):
            inputs, memory, _ = tensors(runtime, [(case["ctx"], case["masses"], .5) for case in part])
            if readout is not None:
                features, anchor = (value.to(runtime.device) for value in shared_inputs(part))
            runtime.odds(inputs, bridge, memory)
    assert len(extracted) == len(cases)
    return extracted, [without[case["ctx"]] for case in cases] if readout is None else None


def extract(args, _weights):
    source = fresh.read(args.data)
    runtime, bridge = load_runtime(args)
    result = {}
    for cohort, group in source["cohorts"].items():
        cases = group["cases"]
        with_memory, without = hidden_features(runtime, bridge, cases)
        result[cohort] = {"attempts": [case["attempt"] for case in cases], "seal": group["seal"],
                          "memory": with_memory, "off": without}
        print(f"{args.model} cohort {cohort}: {len(with_memory)} states", flush=True)
    fresh.write(args.output, {"model": args.model, "bridgeSha256": sha256_file(args.bridge), "cohorts": result})


def inputs(data, feature_paths):
    cohorts = fresh.read(data)["cohorts"]
    cases = [case for run in DEVELOPMENT for case in cohorts[str(run)]["cases"]]
    shared, anchor = shared_inputs(cases)
    sets = {"linear": shared, "mlp": shared}
    for path in feature_paths:
        proof = fresh.read(path)
        name = proof["model"]
        assert name in MODELS and proof["bridgeSha256"] == fresh.BRIDGES[674][name][1]
        arrays = {"memory": [], "off": []}
        for run in map(str, DEVELOPMENT):
            group, seen = cohorts[run], proof["cohorts"][run]
            assert group["seal"] == seen["seal"] and seen["attempts"] == [case["attempt"] for case in group["cases"]]
            for key in arrays:
                arrays[key].extend(seen[key])
        for key, values in arrays.items():
            latent = torch.tensor(values, dtype=torch.float32)
            assert latent.shape == (len(cases), WIDTH) and torch.isfinite(latent).all()
            sets[f"{name}/{key}"] = torch.cat((shared, latent), -1)
    observed = torch.tensor([case["observed"] for case in cases], dtype=torch.float32)
    slices = np.repeat(DEVELOPMENT, [len(cohorts[str(run)]["cases"]) for run in DEVELOPMENT])
    return cases, anchor, sets, observed, slices


def compare(args):
    cases, anchor, sets, observed, slices = inputs(args.data, args.features)
    assert all(f"{model}/memory" in sets for model in MODELS)
    raw = {"exact": torch.tensor([sum(case["masses"][1::2]) for case in cases]),
           "product": torch.tensor([case["controls"]["qwenJoint"] for case in cases])}
    for name, vector in sets.items():
        forecasts = torch.empty_like(observed)
        for cohort in DEVELOPMENT:
            test = torch.from_numpy(slices == cohort)
            readout = fit_readout(vector[~test], anchor[~test], observed[~test], nonlinear=name != "linear")
            forecasts[test] = readout(vector[test], anchor[test])
        raw[name] = forecasts
    domains = {str(run): torch.from_numpy(slices == run) for run in DEVELOPMENT}
    losses = {name: (values.double() - observed).square() for name, values in raw.items()}
    scores = {name: {"overall": float(loss.mean()), **{run: float(loss[mask].mean()) for run, mask in domains.items()}}
              for name, loss in losses.items()}
    indirect = min((name for name in ("linear", "mlp")), key=lambda name: (scores[name]["overall"], name))
    candidate = min((f"{model}/memory" for model in MODELS), key=lambda name: (scores[name]["overall"], name))
    wins = sum(all(scores[candidate][run] < scores[control][run] for control in ("exact", indirect)) for run in domains)
    eligible = wins >= 2 and all(scores[candidate]["overall"] < scores[control]["overall"] for control in ("exact", indirect))
    report = {"run": 678, "scores": scores, "candidate": candidate, "direct": indirect,
              "qualifiesInDevelopment": eligible, "cohortWins": wins, "cases": len(cases),
              "datasetSha256": sha256_file(args.data), "featureSha256": {path.name: sha256_file(path) for path in args.features}}
    return report


def print_report(report):
    print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))


def screen(args, _weights):
    print_report(compare(args))


def train_final(args, _weights):
    report = json.loads(args.screen.read_bytes())
    assert report == compare(args)
    cases, anchor, sets, observed, _ = inputs(args.data, args.features)
    model = report["candidate"].split("/")[0]
    arms = {"internal": report["candidate"], "internalOff": f"{model}/off", "direct": report["direct"]}
    modules = nn.ModuleDict({arm: fit_readout(sets[name], anchor, observed, nonlinear=name != "linear")
                             for arm, name in arms.items()})
    assert not args.output.exists()
    save_file(modules.state_dict(), args.output)
    print_report({"run": PROSPECTIVE, "model": model, "arms": arms, "fitCases": len(cases), "steps": UPDATES,
                  "weightsSha256": sha256_file(args.output), "screenSha256": sha256_file(args.screen),
                  "baseBridgeSha256": fresh.BRIDGES[674][model][1]})


@torch.inference_mode()
def seal(args, weights):
    prepared = fresh.read(args.data)
    fresh.check_evidence(prepared, weights)
    manifest = json.loads(args.manifest.read_bytes())
    assert manifest["run"] == PROSPECTIVE and manifest["model"] == args.model
    assert manifest["weightsSha256"] == sha256_file(args.readouts)
    assert manifest["baseBridgeSha256"] == sha256_file(args.bridge)
    chosen = manifest["arms"]
    assert chosen["internal"] == f"{args.model}/memory" and chosen["internalOff"] == f"{args.model}/off"
    assert chosen["direct"] in ("linear", "mlp")
    modules = nn.ModuleDict({"internal": Readout(SHARED + WIDTH, True), "internalOff": Readout(SHARED + WIDTH, True),
                             "direct": Readout(SHARED, chosen["direct"] == "mlp")})
    modules.load_state_dict(load_file(args.readouts), strict=True)
    modules.eval().requires_grad_(False)
    runtime, bridge = load_runtime(args)
    runtime.model.add_module("rtm_readout", modules.to(runtime.device))
    public = json.loads(args.public.read_bytes())["public"]
    before = list(ordinary_logits(runtime, public, 16, add_special_tokens=True))
    cases = prepared["cases"]
    assert len(cases) == 1024
    accepted = [case for case in cases if case["predicted"]]
    features, anchor = (value.to(runtime.device) for value in shared_inputs(accepted))
    probabilities = {"direct": modules["direct"](features, anchor).cpu().tolist()}
    probabilities["internal"], _ = hidden_features(runtime, bridge, accepted, readout=modules["internal"])
    probabilities["internalOff"], _ = hidden_features(runtime, None, accepted, readout=modules["internalOff"])
    after = ordinary_logits(runtime, public, 16, add_special_tokens=True)
    ordinary = ordinary_metrics(runtime, zip(before, after, strict=True))
    forecasts = {arm: dict(zip((case["attempt"] for case in accepted), values, strict=True))
                 for arm, values in probabilities.items()}
    sealed = {"prepared": prepared, "manifest": manifest, "ordinary": ordinary, "forecasts": forecasts,
              "revision": verify_checkpoint(args.model, args.checkpoint)[1], "publicSha256": sha256_file(args.public),
              "predictorSha256": sha256_file(Path(__file__))}
    commitment = digest(sealed)
    fresh.write(args.output, {"seal": commitment, "sealed": sealed})
    print(commitment, flush=True)


def check_commitment(archive, weights):
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"]
    fresh.check_evidence(sealed["prepared"], weights)
    accepted = {case["attempt"] for case in sealed["prepared"]["cases"] if case["predicted"]}
    assert set(sealed["forecasts"]) == {"internal", "internalOff", "direct"}
    for forecasts in sealed["forecasts"].values():
        assert forecasts.keys() == accepted and all(0 <= p <= 1 for p in forecasts.values())
    return sealed, len(accepted)


def outcome(args, weights):
    archive = fresh.read(args.data)
    assert archive["seal"] == args.published_seal
    sealed, _ = check_commitment(archive, weights)
    scopes = sealed["prepared"]["evidence"]["scopes"]
    fresh.write(args.output, archive | {"outcomes": trial.outcomes_for(scopes, archive["seal"])})


def audit(args, weights):
    archive = fresh.read(args.data)
    sealed, covered = check_commitment(archive, weights)
    observed = {}
    for entry in sealed["prepared"]["evidence"]["scopes"]:
        meta = entry["meta"]
        for row, packet in zip(entry["rows"], archive["outcomes"][meta["name"]], strict=True):
            observed[row["query"]["attempt"]] = trial.verified_outcome(meta, row, packet, archive["seal"], entry["split"])
    cases = [case | {"observed": observed[case["attempt"]]} for case in sealed["prepared"]["cases"]]
    assert len(cases) == len(observed) == 1024
    arms = sealed["forecasts"]
    forecasts = {name: [table.get(case["attempt"], .5) for case in cases] for name, table in arms.items()}
    forecasts["RTM"] = forecasts.pop("internal")
    forecasts["exact"] = [sum(case["masses"][1::2]) for case in cases]
    for name, key in (("product", "qwenJoint"), ("structural", "inferredDirect"), ("empirical", "sameHistoryDirect")):
        forecasts[name] = [case["controls"][key] for case in cases]
    metrics = tool_metrics(cases, forecasts)
    contrasts = metrics["compared"]
    ordinary = sealed["ordinary"]
    gates = {"ordinaryLogitsEqual": sum(item["cases"] for item in ordinary.values()) == 612
             and all(item["maxLogitDelta"] == 0 for item in ordinary.values()), "coverage": covered == len(cases)}
    for baseline in ("exact", "direct"):
        item = contrasts[baseline]
        gates[baseline] = item["overall"] >= .002 and item["interval"][0] > 0 and item["novel"] >= 0
    print_report({"run": PROSPECTIVE, "seal": archive["seal"], "manifest": sealed["manifest"], "coverage": covered,
                  "ordinary": ordinary, "metrics": metrics, "gates": gates, "accepted": all(gates.values())})


def model_arguments(parser):
    for option in ("data", "checkpoint", "bridge", "report", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")


def development_rows(run, path, weights):
    trial.select_fixture(run)
    archive = fresh.read(path)
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"]
    if run == 669:
        evidence = sealed
        cases = fresh.signed_cases(evidence, weights)
    else:
        prepared = sealed["prepared"]
        fresh.check_evidence(prepared, weights)
        evidence, cases = prepared["evidence"], prepared["cases"]
    observed = {}
    for entry in evidence["scopes"]:
        meta, split = entry["meta"], entry["split"]
        for row, packet in zip(entry["rows"], archive["outcomes"][meta["name"]], strict=True):
            observed[row["query"]["attempt"]] = trial.verified_outcome(meta, row, packet, archive["seal"], split)
    assert observed.keys() == {case["attempt"] for case in cases}
    return {"seal": archive["seal"], "cases": [case | {"observed": observed[case["attempt"]]} for case in cases]}


def dataset(args, weights):
    cohorts = {str(run): development_rows(run, path, weights)
               for run, path in zip(DEVELOPMENT, args.archives, strict=True)}
    assert all(len(item["cases"]) == 1024 for item in cohorts.values())
    fresh.write(args.output, {"run": 678, "cohorts": cohorts})
    print(json.dumps({key: item["seal"] for key, item in cohorts.items()}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-weights", type=Path, required=True)
    phases = parser.add_subparsers(dest="phase", required=True)
    assemble = phases.add_parser("dataset")
    assemble.add_argument("--archives", nargs=len(DEVELOPMENT), type=Path, required=True)
    assemble.add_argument("--output", type=Path, required=True)
    assemble.set_defaults(run=dataset)
    collect = phases.add_parser("prepare")
    collect.add_argument("--checkpoint", type=Path, required=True)
    collect.add_argument("--weights", type=Path, required=True)
    collect.add_argument("--release", required=True)
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--startup-timeout", type=float, default=360)
    collect.add_argument("--cohort", type=int, choices=(PROSPECTIVE, 683), default=PROSPECTIVE)
    collect.set_defaults(run=fresh.prepare, reuse_prefix=True)
    export = phases.add_parser("extract")
    model_arguments(export)
    export.set_defaults(run=extract)
    compare = phases.add_parser("screen")
    compare.add_argument("--data", type=Path, required=True)
    compare.add_argument("--features", nargs=len(MODELS), type=Path, required=True)
    compare.set_defaults(run=screen)
    train = phases.add_parser("fit")
    for option in ("data", "screen", "output"):
        train.add_argument(f"--{option}", type=Path, required=True)
    train.add_argument("--features", nargs=len(MODELS), type=Path, required=True)
    train.set_defaults(run=train_final)
    forecast = phases.add_parser("seal")
    model_arguments(forecast)
    for option in ("manifest", "readouts", "public"):
        forecast.add_argument(f"--{option}", type=Path, required=True)
    forecast.set_defaults(run=seal)
    observe = phases.add_parser("outcome")
    observe.add_argument("--data", type=Path, required=True)
    observe.add_argument("--output", type=Path, required=True)
    observe.add_argument("--published-seal", required=True)
    observe.set_defaults(run=outcome)
    review = phases.add_parser("audit")
    review.add_argument("--data", type=Path, required=True)
    review.set_defaults(run=audit)
    args = parser.parse_args()
    torch.set_num_threads(4)
    trial.select_fixture(getattr(args, "cohort", PROSPECTIVE))
    args.run(args, RevisionWeights.load(args.revision_weights))


if __name__ == "__main__":
    main()
