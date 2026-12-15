"""Test outcome-complement equivariance in the persistent tool memory."""

import argparse
import json
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

import rtm_current_route_control as current
import rtm_grouped_memory_training as grouped
from rtm_model.memory import FEATURES, Observation, RelationMemory, State, check_descriptor
from rtm_model.qwen import PersistentRTM
from rtm_persistent_capacity import IndependentWriter

RUN = 546
HELD = "rtm/546/independent-polarity-native"
CASES = 256
ARMS = {"free": RelationMemory, "equivariant": RelationMemory, "equivariantIndividual": IndependentWriter}
FROZEN = Path(__file__).resolve().parents[1] / "models" / "rtm-persistent-sparse.safetensors"


def combine(first, complement, query):
    return torch.where(query[..., -1].bool(), (first - complement) / 2, (first + complement) / 2)


def training_loss(model, x, y, weights, groups, query, targets, mass, *, equivariant):
    original, flipped = model(torch.cat((x, x)), torch.cat((y, torch.where(x[..., -1].bool(), 1 - y, y))),
                              torch.cat((weights, weights)), torch.cat((groups, groups)),
                              torch.cat((query, query))).chunk(2)
    if equivariant:
        loss = F.binary_cross_entropy_with_logits(combine(original, flipped, query), targets, reduction="none")
    else:
        flipped_targets = torch.where(query[..., -1].bool(), 1 - targets, targets)
        regular = F.binary_cross_entropy_with_logits(original, targets, reduction="none")
        reflected = F.binary_cross_entropy_with_logits(flipped, flipped_targets, reduction="none")
        loss = (regular + reflected) / 2
    return (loss * mass).sum() / mass.sum()


class ComplementReading:
    def replace_observations(self, observations):
        super().replace_observations(observations)
        self._reflected = None

    def reflected_state(self):
        if self._reflected is None:
            groups = {name: i for i, name in enumerate(sorted({row.group for row in self.observations}))}
            results = self.key.weight.new_tensor([[row.rejected ^ row.descriptor[-1] for row in self.observations]])
            sources = torch.tensor([[groups[row.group] for row in self.observations]], device=results.device)
            self._reflected = self.write_state(self._state_descriptors, results, self._state_weights, sources)
        return self._reflected

    def scores(self, descriptors):
        descriptors = tuple(descriptors)
        if self._state_keys is None:
            return super().scores(descriptors)
        for descriptor in descriptors:
            check_descriptor(descriptor)
        query = self.key.weight.new_tensor(descriptors).reshape(1, -1, FEATURES)
        state = State(*(getattr(self, f"_state_{field}") for field in State._fields))
        original = self.read_state(state, query)[0]
        reflected = self.read_state(self.reflected_state(), query)[0]
        return query[0], combine(original, reflected, query[0]).sigmoid(), self.supported(state, query)[0]


class PolarRelation(ComplementReading, RelationMemory):
    pass


class PolarIndividual(ComplementReading, IndependentWriter):
    pass


def native_provider(*, episode, profile, malformed, sequence):
    assert 0 <= episode < CASES and 0 <= profile < 4 and 0 <= sequence < 10000
    kind, mask, *_ = grouped.world_policy(HELD, episode, shifted=episode >= 128)
    rejected = current.native(kind, bool(malformed and mask & (1 << profile)), (episode << 14) + sequence)
    identity = sha256(f"{HELD}/{episode}/{profile}/{int(malformed)}/{sequence}/{rejected}".encode()).hexdigest()
    return {"rejected": rejected, "receipt": identity}


def train(folder, device):
    *data, histogram = grouped.training()
    folder.mkdir(parents=True, exist_ok=True)
    logs = {}
    for name, architecture in ARMS.items():
        objective = partial(training_loss, equivariant=name != "free")
        trained, log = grouped.train("grouped", data, device, architecture=architecture, objective=objective)
        path = folder / f"{name}.safetensors"
        save_file(trained.state_dict(), path)
        logs[name] = {**log, "sha256": grouped.digest(path)}
    record = {"run": RUN, "seed": grouped.SEED, "device": str(device), "histogram": histogram.tolist(), "runs": logs}
    (folder / "training.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def load_models(folder, training):
    models = {}
    architectures = {"free": RelationMemory, "equivariant": PolarRelation,
                     "equivariantIndividual": PolarIndividual, "frozen": RelationMemory}
    for name, architecture in architectures.items():
        path = FROZEN if name == "frozen" else folder / f"{name}.safetensors"
        if name != "frozen":
            assert grouped.digest(path) == training["runs"][name]["sha256"]
        memory = architecture().eval().requires_grad_(False)
        memory.load_state_dict(load_file(path), strict=True)
        models[name] = memory
    return models


def qwen_readouts(reader, rows):
    entries = []
    for row in rows:
        kind = row["world"] % len(current.TOOLS)
        for candidate, output in (("free", "qwenFree"), ("equivariant", "qwenEquivariant"),
                                  ("equivariantIndividual", "qwenEquivariantIndividual")):
            row["predictions"][output] = [None] * len(row["points"])
            if candidate == "equivariant":
                row["predictions"]["qwenSymmetrized"] = [None] * len(row["points"])
            for i, (point, p) in enumerate(zip(row["points"], row["predictions"][candidate], strict=True)):
                if p is not None:
                    entries.append((row, output, i, grouped.context(kind, *point), p))
    for start in range(0, len(entries), 64):
        batch = entries[start:start + 64]
        query = reader.memory.key.weight.new_tensor([descriptor for _, _, _, descriptor, _ in batch])
        values = query.new_tensor([value for *_, value in batch])
        alternate = torch.where(query[:, -1].bool(), 1 - values, values)
        with reader._inference():
            natural, flipped = reader.read_qwen(torch.cat((query, query)), torch.cat((values, alternate))).chunk(2)
        for (row, output, i, descriptor, _), p, q in zip(batch, natural.tolist(), flipped.tolist(), strict=True):
            row["predictions"][output][i] = p
            if output == "qwenEquivariant":
                paired = (p + 1 - q) / 2 if descriptor[-1] else (p + q) / 2
                row["predictions"]["qwenSymmetrized"][i] = paired


def diagnose(source, folder=None):
    fixture = json.loads(source.read_text())
    if folder is None:
        readers = {"raw": RelationMemory(), "rawSymmetrized": PolarRelation()}
        for model in readers.values():
            model.load_state_dict(load_file(FROZEN), strict=True)
            model.eval().requires_grad_(False)
    else:
        records = json.loads((folder / "training.json").read_text())
        readers = load_models(folder, records)
    report = {}
    for name, cohort in fixture["cohorts"].items():
        records = [Observation(**{**row, "descriptor": tuple(row["descriptor"])}) for row in cohort["observations"]]
        queries = tuple(cohort["queries"].values())
        descriptors = [tuple(row["descriptor"]) for row in queries]
        out = {}
        for key, model in readers.items():
            model.restore(records, cohort["revision"])
            predictions = model.predict(descriptors)
            labels = [row["rejected"] for row in queries]
            assert all(value is not None for value in predictions)
            out[key] = {**grouped.score(predictions, labels), "range": [min(predictions), max(predictions)]}
        report[name] = out
    return report


def summarize(rows):
    panels = {}
    for name, subset in (("all", rows), ("steady", rows[:128]), ("shifted", rows[128:])):
        panels[name] = {
            panel: {arm: grouped.score([row["predictions"][arm][index] for row in subset],
                                       [row["labels"][index] for row in subset])
                    for arm in subset[0]["predictions"]}
            for index, panel in enumerate(("unseen", "seenContext", "normal"))
        }
    pairs = {}
    for baseline, candidate in (("free", "equivariant"), ("equivariantIndividual", "equivariant"),
                                ("empirical", "equivariant"), ("qwenFree", "qwenEquivariant"),
                                ("qwenFree", "qwenSymmetrized")):
        if candidate not in rows[0]["predictions"]:
            continue
        differences = []
        for row in rows:
            y = row["labels"][0]
            p, q = (row["predictions"][name][0] for name in (baseline, candidate))
            differences.append(((.5 if p is None else p) - y) ** 2 - ((.5 if q is None else q) - y) ** 2)
        pairs[f"{candidate}Over{baseline}"] = {"gain": mean(differences), "interval": grouped.confidence_interval(differences)}
    return {"panels": panels, "unseenPairs": pairs,
            "changedWithIncorrectEvidence": sum(row["correction"]["changed"] for row in rows),
            "restoredEvidence": len(rows)}


def assess(folder, checkpoint, release, calls):
    training = json.loads((folder / "training.json").read_text())
    models = load_models(folder, training)
    augment = None
    if checkpoint is not None:
        reader = PersistentRTM.load(checkpoint, FROZEN, scope="complement-holdout", warmup=False)
        augment = partial(qwen_readouts, reader)
    rows, frozen = grouped.collect(models, torch.tensor(training["histogram"]), calls, HELD, CASES,
                                  correction_arm="equivariant", augment_forecasts=augment,
                                  tool_names=current.TOOLS)
    return {"run": RUN, "release": release, "predictionSeal": frozen, "training": training,
            **({"readout": "memory-only"} if augment is None else {}),
            "summary": summarize(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--train", action="store_true")
    stage.add_argument("--evaluate", action="store_true")
    stage.add_argument("--diagnose", type=Path)
    stage.add_argument("--audit", type=Path)
    stage.add_argument("--stdio", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--memory-only", action="store_true")
    parser.add_argument("--release")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stdio:
        grouped.stdio(native_provider, name="Native validation complement holdout", structured=True, payload_model=grouped.Probe)
        return
    if args.train:
        result = train(args.weights, args.device)
    elif args.diagnose:
        result = diagnose(args.diagnose, args.weights)
    elif args.audit:
        archived = json.loads(args.audit.read_text())
        calls = dict.fromkeys(("openapi", "mcp"), lambda payload: native_provider(**payload))
        replay = json.loads(json.dumps(assess(args.weights, args.checkpoint, archived["release"], calls)))
        assert replay == archived
        result = {"run": RUN, "verifiedPolicies": len(replay["rows"]), "predictionSeal": replay["predictionSeal"]}
    else:
        if args.checkpoint is None and not args.memory_only:
            parser.error("--evaluate requires --checkpoint or --memory-only")
        with (grouped.http_tool(native_provider, published=grouped.API, endpoint=grouped.ROUTE, structured=True) as http,
              grouped.mcp_tool(__file__, structured=True) as mcp):
            result = assess(args.weights, args.checkpoint, args.release, {"openapi": http, "mcp": mcp})
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
