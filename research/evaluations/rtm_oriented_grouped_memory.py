"""Test direction and context identity in the grouped relation slots."""

import argparse
import json
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean

import rtm_grouped_memory_training as base
import torch
from safetensors.torch import load_file, save_file

from rtm_model.memory import (
    CAPABILITIES,
    SLOTS,
    WIDTH,
    RelationMemory,
    State,
)

RUN = 524
HOLD = "rtm/524/native-held"
ARMS = {name: config for name, config in (
    ("unsignedShared", (False, False)),
    ("orientedShared", (True, False)),
    ("unsignedRouted", (False, True)),
    ("orientedRouted", (True, True)),
)}
PRIMARY = "orientedRouted"


def relation_input(first, second, before, after, *, oriented):
    delta = first - second
    outcome = before - after
    if oriented:
        contrast = outcome * delta[..., CAPABILITIES:CAPABILITIES + 2].sum(dim=-1)
    else:
        contrast = outcome.abs()
    return torch.cat((first + second, delta.abs(), (before + after).unsqueeze(-1), contrast.unsqueeze(-1)), dim=-1)


def face(first, second):
    contexts = slice(CAPABILITIES, CAPABILITIES + 2)
    axis = (first[..., CAPABILITIES + 1] != second[..., CAPABILITIES + 1]).long()
    fixed = (first[..., contexts] + second[..., contexts] == 2).long()
    return 2 * axis + torch.where(axis == 0, fixed[..., 1], fixed[..., 0])


class OrientedMemory(RelationMemory):
    def __init__(self, oriented, routed):
        super().__init__()
        self.oriented = oriented
        self.routed = routed

    def write_state(self, descriptors, outcomes, mass, groups):
        keys = self.key(descriptors).tanh()
        values = self.experience(torch.cat((descriptors, outcomes.unsqueeze(-1)), dim=-1))
        i, j = torch.triu_indices(descriptors.shape[1], descriptors.shape[1], 1, device=descriptors.device)
        first, second = descriptors[:, i], descriptors[:, j]
        delta = (first - second).abs()
        axes = delta[..., CAPABILITIES:CAPABILITIES + 2]
        eligible = ((delta[..., :CAPABILITIES].sum(-1) == 0) & (groups[:, i] != groups[:, j])
                    & (first[..., -1] == 1) & (second[..., -1] == 1) & (axes.sum(-1) == 1))
        pair_mass = mass[:, i] * mass[:, j] * eligible
        contrasts = ((axes * pair_mass.unsqueeze(-1)).sum(dim=1) > 0)
        pairs = relation_input(first, second, outcomes[:, i], outcomes[:, j], oriented=self.oriented)
        addresses, content = self.write(pairs).split((SLOTS, WIDTH), dim=-1)
        if self.routed:
            slot_faces = torch.arange(SLOTS, device=addresses.device) // (SLOTS // 4)
            allowed = face(first, second).unsqueeze(-1) == slot_faces
            addresses = addresses.masked_fill(~allowed, -torch.inf)
        amounts = addresses.softmax(dim=-1) * pair_mass.unsqueeze(-1)
        relations = amounts.transpose(1, 2) @ content / (amounts.sum(dim=1).unsqueeze(-1) + .05)
        return State(descriptors, mass, keys, values, relations, contrasts)


def audit_pairs():
    features = torch.tensor(base.QUERIES, dtype=torch.float32)
    x, y, a, b = torch.tensor(tuple(product(range(len(features)), range(len(features)), (0, 1), (0, 1)))).T
    first, second = features[x], features[y]
    before, after = a.float(), b.float()
    for oriented in (False, True):
        assert torch.equal(relation_input(first, second, before, after, oriented=oriented),
                           relation_input(second, first, after, before, oriented=oriented))
    assert torch.equal(face(first, second), face(second, first))
    delta = (first - second).abs()
    allowed = (delta[..., :CAPABILITIES].sum(-1) == 0) & (first[..., -1] == 1) & (second[..., -1] == 1)
    allowed &= delta[..., CAPABILITIES:CAPABILITIES + 2].sum(-1) == 1
    signed = relation_input(first, second, before, after, oriented=True)[..., -1]
    flipped = relation_input(first, second, after, before, oriented=True)[..., -1]
    assert torch.equal(signed[allowed], -flipped[allowed])
    return {"inputOutcomePairs": len(x), "validEdges": int(allowed.sum()),
            "signedOutcomeReversals": int((allowed & (signed != flipped)).sum())}


def summarize(rows, legacy):
    aggregate = base.summarize(rows, legacy)
    population = aggregate["panels"]["all"]
    novel = population["unseen"]
    gain = {k: metrics["brier"] - novel[PRIMARY]["brier"] for k, metrics in novel.items() if k != PRIMARY}
    regressions = {name: population[name][PRIMARY]["brier"] - population[name]["grouped"]["brier"]
                   for name in ("seenContext", "normal")}
    regressions.update({name: values["arms"][PRIMARY]["brier"] - values["arms"]["grouped"]["brier"] for name, values in legacy.items()})
    paired = {}
    for arm in ("grouped", "empirical", "orientedShared", "unsignedRouted"):
        changes = [
            base.score([row["predictions"][arm][0]], row["labels"][:1])["brier"]
            - base.score([row["predictions"][PRIMARY][0]], row["labels"][:1])["brier"] for row in rows
        ]
        paired[arm] = {"mean": mean(changes), "interval": base.confidence_interval(changes)}
    keep = (gain["grouped"] >= .01 and gain["orientedShared"] >= .005 and gain["unsignedRouted"] >= .005
            and gain["empirical"] >= -.005 and novel[PRIMARY]["coverage"] >= .95 and max(regressions.values()) <= .02)
    return {"panels": aggregate["panels"], "unseenGains": gain, "regressions": regressions, "paired": paired,
            "researchKeep": keep, "correctionsChanged": aggregate["correctionsChanged"]}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--distilled", type=Path)
    parser.add_argument("--release", required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    metadata = args.weights_dir / "training.json"
    pair_audit = audit_pairs()
    if args.train:
        examples = base.training()
        args.weights_dir.mkdir(parents=True, exist_ok=True)
        runs = {}
        for name, (oriented, routed) in ARMS.items():
            model, log = base.train(name, examples[:-1], args.device, architecture=partial(OrientedMemory, oriented, routed))
            path = args.weights_dir / f"{name}.safetensors"
            save_file(model.state_dict(), path)
            runs[name] = {**log, "sha256": base.digest(path)}
        assert len({log["parameters"] for log in runs.values()}) == 1
        log = {"run": RUN, "release": args.release, "device": args.device, "seed": base.SEED,
               "histogram": examples[-1].tolist(), "audit": pair_audit, "runs": runs}
        metadata.write_text(json.dumps(log, indent=2, sort_keys=True) + "\n")
        print(json.dumps(log, sort_keys=True))
        return
    if args.controls is None or args.distilled is None:
        parser.error("Evaluation requires both fixed R522 and R523 controls.")
    logs = json.loads(metadata.read_text())
    controls = json.loads((args.controls / "training.json").read_text())
    distilled = json.loads((args.distilled / "training.json").read_text())
    assert logs["histogram"] == controls["histogram"] == distilled["teacherHistogram"]
    histogram = torch.tensor(logs["histogram"])
    models = {}
    for name, (oriented, routed) in ARMS.items():
        path = args.weights_dir / f"{name}.safetensors"
        assert base.digest(path) == logs["runs"][name]["sha256"]
        model = OrientedMemory(oriented, routed)
        model.load_state_dict(load_file(path), strict=True)
        models[name] = model.eval().requires_grad_(False)
    frozen = Path(__file__).resolve().parents[1] / "models/rtm-persistent-sparse.safetensors"
    for name in (*base.ARMS, "frozen", "distilled"):
        path = {"frozen": frozen, "distilled": args.distilled / "distilled.safetensors"}.get(name, args.controls / f"{name}.safetensors")
        if name in base.ARMS:
            assert base.digest(path) == controls["runs"][name]["sha256"]
        if name == "distilled":
            assert base.digest(path) == distilled["distilled"]["sha256"]
        model = base.IndependentWriter() if name == "individual" else RelationMemory()
        model.load_state_dict(load_file(path), strict=True)
        models[name] = model.eval().requires_grad_(False)
    assert len({sum(p.numel() for p in model.parameters()) for model in models.values()}) == 1
    if args.audit:
        result = json.loads(args.audit.read_text())
        assert result["release"] == args.release and result["training"] == logs and result["frozenWeights"] == base.digest(frozen)
        print(json.dumps(base.audit(result, models, histogram, split=HOLD, run=RUN, arm=PRIMARY, summarize_result=summarize)))
        return
    with (base.http_tool(partial(base.resolve, HOLD), published=base.API, endpoint=base.ROUTE, structured=True) as http,
          base.mcp_tool(base.__file__, arguments=(HOLD,), structured=True) as mcp):
        rows, sealed = base.collect(models, histogram, {"openapi": http, "mcp": mcp}, HOLD, 256, correction_arm=PRIMARY)
    compared = {name: models[name] for name in (PRIMARY, "grouped", "frozen")}
    legacy = {"legacyDense": base.legacy_evaluate(compared, f"{HOLD}/legacy-dense", 96, target=True),
              "legacySparse": base.legacy_evaluate(compared, f"{HOLD}/legacy-sparse", 96, target=True, select_support=base.sparse_support)}
    result = {"run": RUN, "release": args.release, "training": logs, "frozenWeights": base.digest(frozen),
              "predictionSeal": sealed, "legacy": legacy, "summary": summarize(rows, legacy), "rows": rows}
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))


if __name__ == "__main__":
    main()
