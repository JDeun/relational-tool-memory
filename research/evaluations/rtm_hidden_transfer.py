"""Transfer a frozen contextual decoder to new policy streams."""

import argparse
from pathlib import Path

import numpy as np
import rtm_experience_trial as stream
import rtm_fresh_backbone_trial as fresh
import rtm_hidden_fidelity as fidelity
import rtm_one_pair_trial as one
import rtm_product_revision_prospective as trial
import torch
from rtm_internal_readout import SHARED, inputs, print_report, sha256_file
from safetensors.torch import load_file, save_file

from rtm_model.revision_evidence import digest

FORM = "quadratic"
MODEL = "olmo-1b"


def fit(data, features):
    cases, _, sets, _, _ = inputs(data, features)
    raw = sets[f"{MODEL}/memory"][:, SHARED:].double() - sets[f"{MODEL}/off"][:, SHARED:].double()
    ctx = torch.tensor([c["ctx"] for c in cases])
    exact = torch.tensor([sum(c["masses"][1::2]) for c in cases], dtype=torch.float64)
    result = {}
    for key in range(4):
        use = ctx == key
        for i, tensor in enumerate(fidelity.fit(raw[use], exact[use], FORM, 0.0001)):
            result[f"ctx{key}.{i}"] = tensor.contiguous()
    return result


def apply(raw, contexts, weights):
    p = torch.full((len(raw),), torch.nan, dtype=torch.float64)
    for key in range(4):
        test = contexts == key
        p[test] = fidelity.predict(raw[test], FORM, tuple(weights[f"ctx{key}.{i}"] for i in range(4)))
    assert torch.isfinite(p).all()
    return p.numpy()


def score(run, cases, proof, params, scopes, archive):
    trial.select_fixture(run)
    group = proof["cohorts"][str(run)]
    rows = [{"attempt": c["attempt"], "masses": c["memory"], "ctx": c["ctx"]} for c in cases]
    assert group["seal"] == digest(rows) and [c["attempt"] for c in cases] == group["attempts"]
    labels = []
    for scope in scopes:
        meta = scope["meta"]
        packets = archive["outcomes"][meta["name"]]
        for row, packet in zip(scope["rows"], packets, strict=True):
            assert row["query"]["attempt"] == cases[len(labels)]["attempt"]
            labels.append(trial.verified_outcome(meta, row, packet, archive["seal"], scope["split"]))
    assert len(labels) == len(cases) == 1024
    raw = torch.tensor(group["memory"], dtype=torch.float64) - torch.tensor(group["off"], dtype=torch.float64)
    ctx = torch.tensor([r["ctx"] for r in rows])
    exact = np.array([sum(r["masses"][1::2]) for r in rows])
    prediction = apply(raw, ctx, params)
    estimates = {"quadratic": prediction, "exact": exact, "off": apply(torch.zeros_like(raw), ctx, params)}
    if run == 693:
        (old,) = [p for p in archive["sealed"]["proofs"] if p["model"] == MODEL]
        assert old["inputs"] == digest(stream.inputs(cases))
        estimates["oldOlmo"] = np.asarray(old["predictions"]["on"])
    losses = {k: (x - labels) ** 2 for k, x in estimates.items()}
    novel = np.asarray([c["novel"] for c in cases])
    return {
        "mse": float(((prediction - exact) ** 2).mean()),
        "seal": archive["seal"],
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "gains": {k: one.comparison(v - losses["quadratic"], novel) for k, v in losses.items() if k != "quadratic"},
    }


def replay(args):
    params = load_file(args.weights)
    proof = fresh.read(args.proof)
    assert proof["model"] == MODEL and proof["bridgeSha256"] == fresh.BRIDGES[674][MODEL][1]
    results = {}
    for path, runs in ((args.stream, (693,)), (args.excursion, (696, 697))):
        archive = fresh.read(path)
        assert digest(archive["sealed"]) == archive["seal"]
        data = archive["sealed"]["data"]
        for i, run in enumerate(runs):
            cases = data["cases"][1024 * i : 1024 * (i + 1)]
            scopes = data["scopes"] if run == 693 else data["groups"][str(run)]
            results[str(run)] = score(run, cases, proof, params, scopes, archive)
    return {
        "run": 699,
        "replay": results,
        "parameters": sum(v.numel() for v in params.values()),
        "weights": sha256_file(args.weights),
        "states": sha256_file(args.proof),
        "approximationPass": all(v["mse"] <= 0.0005 for v in results.values()),
        "beatsPriorReadout": results["693"]["gains"]["oldOlmo"]["gain"] >= 0.002,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    modes = parser.add_subparsers(dest="phase", required=True)
    train = modes.add_parser("fit")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--features", type=Path, nargs=2, required=True)
    test = modes.add_parser("replay")
    for name in ("proof", "stream", "excursion"):
        test.add_argument("--" + name, type=Path, required=True)
    torch.set_num_threads(4)
    args = parser.parse_args()
    if args.phase == "fit":
        assert not args.weights.exists()
        save_file(fit(args.data, args.features), args.weights)
    else:
        print_report(replay(args))
