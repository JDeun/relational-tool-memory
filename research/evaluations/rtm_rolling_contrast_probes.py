"""Learn from scoped execution contrasts, then choose one native follow-up probe."""

import argparse
import json
from functools import lru_cache, partial
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import rtm_grouped_memory_training as base
import torch
from rtm_oriented_grouped_memory import relation_input
from safetensors.torch import load_file, save_file
from torch import nn

from rtm_model.memory import SLOTS, WIDTH, RelationMemory

RUN = 525
TRAIN, HOLD = "rtm/525/development", "rtm/525/native-held"
ARM_NAMES = ("relation", "individual", "directHistory", "directPooled", "fixed")
REGIMES = ((3, 12), (5, 10), (6, 9), (0, 15))
CHOICES = tuple(range(16))
SEED, STEPS, TRAIN_CASES, HELD_CASES = 52501, 600, 4096, 480


def law(first, second, high, low):
    masses = [1] * 16
    for family, amount in ((first, high), (second, low)):
        for mask in REGIMES[family]:
            masses[mask] += amount
    assert sum(masses) == 80
    return tuple(masses)


INDEPENDENT = tuple(sum(counts) // 4 for counts in zip(*(law(d, d, 32, 0) for d in range(4)), strict=True))
DEVELOPMENT = [(6, law(d, d, 32, 0)) for d in range(4)]
DEVELOPMENT += [(1, law(a, b, 24, 8)) for a, b in product(range(4), repeat=2) if a != b]
DEVELOPMENT.append((12, INDEPENDENT))


@lru_cache(maxsize=HELD_CASES)
def world(split, index):
    rng = Random(f"{split}/{index}")
    primary, secondary = rng.sample(range(4), 2)
    if split == TRAIN:
        group = ("stable", "stable", "mixed", "independent")[(index // 8) % 4]
    else:
        group = "stable" if index < 192 else "mixed" if index < 384 else "independent"
    if group == "stable":
        masses = law(primary, primary, 32, 0)
    elif group == "mixed":
        masses = law(primary, secondary, 24, 8) if split == TRAIN else law(primary, secondary, 18, 14)
    else:
        masses = INDEPENDENT
    masks = rng.choices(CHOICES, weights=masses, k=5)
    origins = [rng.randrange(4) for _ in range(4)]
    faces = [(cell, cell ^ rng.choice((1, 2))) for cell in origins]
    return index % len(base.TOOLS), group, masks, faces, rng.randrange(4)


def observed(mask, cell):
    return int(bool(mask & (1 << cell)))


def resolve(split, *, episode, profile, malformed, sequence):
    index, appearance = divmod(episode, 5)
    kind, _, masks, _, _ = world(split, index)
    rejected = base.native(kind, observed(masks[appearance], profile), malformed, sequence)
    receipt = sha256(f"{split}/{episode}/{profile}/{int(malformed)}/{sequence}/{rejected}".encode()).hexdigest()
    return {"rejected": rejected, "receipt": receipt}


class HistoryMemory(nn.Module):
    def __init__(self, paired):
        super().__init__()
        self.paired = paired
        writer = RelationMemory()
        self.experience, self.write = writer.experience, writer.write
        self.combine = nn.Sequential(nn.Linear((SLOTS + 1) * WIDTH, 64), nn.GELU())
        self.prior = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 16))

    def encode(self, descriptors, outcomes):
        # A write never combines observations from different historical executions.
        experience = self.experience(torch.cat((descriptors, outcomes.unsqueeze(-1)), dim=-1)).mean(dim=-2)
        if self.paired:
            left, right = descriptors.unbind(dim=-2)
            before, after = outcomes.unbind(dim=-1)
            entries = relation_input(left, right, before, after, oriented=False).unsqueeze(-2)
        else:
            labels = outcomes.unsqueeze(-1)
            entries = torch.cat((descriptors, 1 - descriptors, labels, 1 - labels), dim=-1)
        addresses, content = self.write(entries).split((SLOTS, WIDTH), dim=-1)
        amounts = addresses.softmax(dim=-1) / entries.shape[-2]
        slots = amounts.transpose(-2, -1) @ content / (amounts.sum(dim=-2).unsqueeze(-1) + .05)
        return torch.cat((experience, slots.flatten(start_dim=-2)), dim=-1)

    def forward(self, descriptors, outcomes):
        return self.prior(self.combine(self.encode(descriptors, outcomes)).mean(dim=-2))


def encode_history(kind, history):
    return ([[base.context(kind, cell, 1) for cell, _ in pair] for pair in history],
            [[label for _, label in pair] for pair in history])


def train(out, release, device):
    examples, labels = [], []
    for index in range(TRAIN_CASES):
        kind, _, masks, faces, _ = world(TRAIN, index)
        history = [[(cell, observed(mask, cell)) for cell in cells] for mask, cells in zip(masks[:4], faces, strict=True)]
        examples.append(encode_history(kind, history))
        labels.append(masks[-1])
    descriptors, outcomes = (torch.tensor(items, dtype=torch.float32, device=device) for items in zip(*examples, strict=True))
    targets = torch.tensor(labels, device=device)
    out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for name in ARM_NAMES[:2]:
        torch.manual_seed(SEED)
        generator = torch.Generator().manual_seed(SEED)
        model = HistoryMemory(name == "relation").to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        losses = []
        for step in range(STEPS):
            indices = torch.randint(TRAIN_CASES, (64,), generator=generator).to(device)
            loss = nn.functional.cross_entropy(model(descriptors[indices], outcomes[indices]), targets[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % 100 == 0 or step == STEPS - 1:
                losses.append(float(loss.detach()))
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        path = out / f"{name}.safetensors"
        save_file(model.cpu().state_dict(), path)
        runs[name] = {"parameters": sum(p.numel() for p in model.parameters()), "loss": losses,
                      "sha256": base.digest(path)}
    assert runs["relation"]["parameters"] == runs["individual"]["parameters"]
    metadata = {"run": RUN, "release": release, "steps": STEPS, "device": device, "seed": SEED, "arms": runs}
    (out / "training.json").write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")


def direct(history):
    masses = [0] * 16
    for weight, policies in DEVELOPMENT:
        for pair in history:
            weight *= sum(mass for mask, mass in enumerate(policies)
                          if all(observed(mask, cell) == label for cell, label in pair))
        for mask, mass in enumerate(policies):
            masses[mask] += weight * mass
    return masses


def filter_masks(prior, known):
    return [mass if all(observed(mask, cell) == label for cell, label in known) else 0
            for mask, mass in enumerate(prior)]


def probability(masses, cell):
    return sum(mass for mask, mass in enumerate(masses) if observed(mask, cell)) / sum(masses)


def plan(prior, anchor, label, fixed=False):
    current = filter_masks(prior, [(anchor, label)])
    held = anchor ^ 3
    candidates = sorted((anchor ^ 1, anchor ^ 2))
    risks = []
    for cell in candidates:
        groups = [filter_masks(current, [(cell, outcome)]) for outcome in (0, 1)]
        risks.append(sum(sum(masses) * probability(masses, held) * (1 - probability(masses, held)) for masses in groups)
                     / sum(current))
    better = candidates[0] if risks[1] >= risks[0] - .000001 else candidates[1]
    return {"choose": anchor ^ 1 if fixed else better, "candidates": candidates, "risks": risks,
            "initial": probability(current, held)}


@torch.no_grad()
def encode(model, kind, history):
    descriptors, outcomes = (torch.tensor(values, dtype=torch.float32).unsqueeze(0) for values in encode_history(kind, history))
    slots = model.encode(descriptors, outcomes)
    prior = model.prior(model.combine(slots).mean(dim=-2)).softmax(dim=-1)[0].tolist()
    return slots, prior


def predict(prior, anchor, label, cell, receipt):
    return probability(filter_masks(prior, [(anchor, label), (cell, receipt["rejected"])]), anchor ^ 3)


def collect(models, calls, split=HOLD, count=HELD_CASES):
    rows = []
    staged = []
    for index in range(count):
        kind, group, _, faces, anchor = world(split, index)
        transport = ("openapi", "mcp")[(index // 4) % 2]
        take = partial(base.take, calls[transport], split)
        history_calls = [[[cell, take(5 * index + appearance, cell, 1, side)] for side, cell in enumerate(cells)]
                         for appearance, cells in enumerate(faces)]
        history = [[(cell, receipt["rejected"]) for cell, receipt in pair] for pair in history_calls]
        initial = take(5 * index + 4, anchor, 1, 0)
        label = initial["rejected"]
        slots, relation = encode(models["relation"], kind, history)
        _, individual = encode(models["individual"], kind, history)
        direct_history = direct(history)
        priors = dict(zip(ARM_NAMES, (relation, individual, direct_history, direct(()), direct_history), strict=True))
        plans = {name: plan(prior, anchor, label, fixed=name == "fixed") for name, prior in priors.items()}
        row = {"world": index, "tool": base.TOOLS[kind], "group": group, "transport": transport, "history": history_calls,
               "anchor": anchor, "initial": initial, "held": anchor ^ 3, "plans": plans}
        rows.append(row)
        staged.append((take, history, slots, priors))
    plan_seal = base.seal(rows)

    for row, (take, history, slots, priors) in zip(rows, staged, strict=True):
        index, anchor, label = row["world"], row["anchor"], row["initial"]["rejected"]
        choices = {name: recorded["choose"] for name, recorded in row["plans"].items()}
        receipts = {cell: take(5 * index + 4, cell, 1, 10 + cell) for cell in sorted(set(choices.values()))}
        picks = {**choices, "directOnRelation": choices["relation"], "relationOnDirect": choices["directHistory"]}
        reads = {**priors, "directOnRelation": priors["directHistory"], "relationOnDirect": priors["relation"]}
        row["probes"] = [[cell, receipt] for cell, receipt in receipts.items()]
        row["predictions"] = {name: predict(reads[name], anchor, label, cell, receipts[cell]) for name, cell in picks.items()}

        # A wrong historical reading changes only the affected run before receipt-based restoration.
        kind = index % len(base.TOOLS)
        changed = [pair.copy() for pair in history]
        cell, original = changed[0][1]
        changed[0][1] = (cell, 1 - original)
        wrong_slots, wrong_prior = encode(models["relation"], kind, changed)
        wrong_plan = plan(wrong_prior, anchor, label)
        replay = take(5 * index, cell, 1, 200)
        assert replay["rejected"] == original
        changed[0][1] = (cell, replay["rejected"])
        restored_slots, restored_prior = encode(models["relation"], kind, changed)
        assert torch.equal(restored_slots, slots) and priors["relation"] == restored_prior
        assert plan(restored_prior, anchor, label) == row["plans"]["relation"]
        selected = choices["relation"]
        assert predict(restored_prior, anchor, label, selected, receipts[selected]) == row["predictions"]["relation"]
        row["correction"] = {"receipt": replay, "slotsChanged": not torch.equal(slots, wrong_slots),
                             "choiceChanged": wrong_plan["choose"] != selected,
                             "predictionChanged": predict(wrong_prior, anchor, label, selected, receipts[selected]) != row["predictions"]["relation"]}
    forecast_seal = base.seal(rows)

    for row, (take, _, _, _) in zip(rows, staged, strict=True):
        row["heldReceipt"] = take(5 * row["world"] + 4, row["held"], 1, 100)
    return {"rows": rows, "planSeal": plan_seal, "forecastSeal": forecast_seal, "summary": summarize(rows)}


def summarize(rows):
    def error(row, name):
        return (row["predictions"][name] - row["heldReceipt"]["rejected"]) ** 2

    groups = {"all": rows}
    for key in ("group", "tool", "transport"):
        for value in sorted({row[key] for row in rows}):
            groups[value] = [row for row in rows if row[key] == value]
    names = rows[0]["predictions"]
    panels = {key: {name: mean(error(row, name) for row in selected) for name in names}
              for key, selected in groups.items()}
    compared = ("individual", "directHistory", "directPooled")
    gains = {name: [error(row, name) - error(row, "relation") for row in rows] for name in compared}
    improvements = {name: {"mean": mean(values), "interval": base.confidence_interval(values)} for name, values in gains.items()}
    degradation = max(scores["relation"] - scores["directHistory"] for key, scores in panels.items() if key != "all")
    keep = all(stats["mean"] >= .01 and stats["interval"][0] > 0 for stats in improvements.values()) and degradation <= .005
    changed = {key: sum(row["correction"][key] for row in rows) for key in ("slotsChanged", "choiceChanged", "predictionChanged")}
    return {"panels": panels, "gains": improvements, "maxDegradation": degradation, "keep": keep, "correction": changed,
            "differentFromDirect": sum(row["plans"]["relation"]["choose"] != row["plans"]["directHistory"]["choose"] for row in rows)}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--audit", type=Path)
    mode.add_argument("--stdio", action="store_true")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--release")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.stdio:
        base.stdio(partial(resolve, HOLD), structured=True, payload_model=base.Probe)
        return
    if not args.weights_dir or not args.release:
        parser.error("--weights-dir and --release are required outside the MCP provider.")
    torch.set_num_threads(4)
    if args.train:
        train(args.weights_dir, args.release, args.device)
        return
    metadata = json.loads((args.weights_dir / "training.json").read_text())
    assert metadata["release"] == args.release
    models = {}
    for name in ARM_NAMES[:2]:
        path = args.weights_dir / f"{name}.safetensors"
        assert base.digest(path) == metadata["arms"][name]["sha256"]
        model = HistoryMemory(name == "relation")
        model.load_state_dict(load_file(path), strict=True)
        models[name] = model.eval()
    result = {"training": metadata}
    if args.audit:
        def replay(payload):
            return resolve(HOLD, **payload)

        result.update(collect(models, dict.fromkeys(("openapi", "mcp"), replay)))
        assert result == json.loads(args.audit.read_text())
        print(json.dumps({"verifiedWorlds": len(result["rows"]), "planSeal": result["planSeal"], "forecastSeal": result["forecastSeal"]}))
    else:
        with (base.http_tool(partial(resolve, HOLD), published=base.API, endpoint=base.ROUTE, structured=True) as http,
              base.mcp_tool(__file__, structured=True) as mcp):
            result.update(collect(models, {"openapi": http, "mcp": mcp}))
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
