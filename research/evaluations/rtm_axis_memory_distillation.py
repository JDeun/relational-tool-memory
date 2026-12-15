"""Transfer an eight-view relation teacher to one condition orientation."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from safetensors.torch import load_file, save_file

import rtm_axis_symmetric_memory as axis
import rtm_complement_memory as complement
import rtm_grouped_memory_training as grouped
from rtm_model.memory import CAPABILITIES

RUN = 548
HELD = "rtm/548/independent-axis-student"
SEED = 54801


def orient(points, transform):
    flip_first, flip_second, swap = transform
    contexts = points[..., CAPABILITIES:CAPABILITIES + 2]
    if swap:
        contexts = contexts.flip(-1)
    shift = points.new_tensor((flip_first, flip_second))
    return torch.cat((points[..., :CAPABILITIES], (contexts - shift).abs(), points[..., -1:]), dim=-1)


@torch.no_grad()
def soft_targets(model, x, y, mass, groups, query, targets):
    labels = []
    for first in range(0, len(x), 32):
        desc, out, weights, source, truth = (tensor[first:first + 32] for tensor in (x, y, mass, groups, targets))
        answers, support = [], []
        for transform in axis.TRANSFORMS:
            evidence = orient(desc, transform)
            questions = orient(query, transform).expand(len(desc), -1, -1)
            first_state = model.write_state(evidence, out, weights, source)
            mirrored = torch.where(evidence[..., -1].bool(), 1 - out, out)
            alternate_state = model.write_state(evidence, mirrored, weights, source)
            logits = complement.combine(model.read_state(first_state, questions),
                                        model.read_state(alternate_state, questions), questions)
            answers.append(logits.sigmoid())
            support.append(model.supported(first_state, questions))
        predicted = torch.stack(answers).mean(0)
        eligible = torch.stack(support).all(0)
        same = (desc[:, :, None, :] == query[:, None, :, :]).all(-1)
        seen = (same & (weights[:, :, None] > 0)).any(1)
        blend = eligible & query[..., -1].bool() & ~seen
        labels.append(torch.where(blend, .25 * truth + .75 * predicted, truth))
    return torch.cat(labels)


def trained_memory(path, device):
    model = complement.PolarRelation().to(device)
    model.load_state_dict(load_file(path), strict=True)
    return model


def train(base, output, device):
    x, y, mass, _isolated, targets, weights, groups, histogram = grouped.training()
    x, y, mass, targets, weights, groups = [tensor.to(device) for tensor in (x, y, mass, targets, weights, groups)]
    query = x.new_tensor(grouped.QUERIES).unsqueeze(0)
    initial = base / "equivariant.safetensors"
    soft = soft_targets(trained_memory(initial, device), x, y, mass, groups, query, targets)
    output.mkdir(parents=True, exist_ok=True)
    runs = {}
    for name, expected in (("augmented", targets), ("student", soft)):
        torch.manual_seed(SEED)
        rng = torch.Generator().manual_seed(SEED)
        model = trained_memory(initial, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        log = []
        for step in range(grouped.STEPS):
            selected = torch.randint(len(x), (grouped.BATCH,), generator=rng).to(device)
            transform = axis.TRANSFORMS[int(torch.randint(len(axis.TRANSFORMS), (), generator=rng))]
            inputs, questions = orient(x[selected], transform), orient(query.expand(grouped.BATCH, -1, -1), transform)
            optimizer.zero_grad(set_to_none=True)
            loss = complement.training_loss(model, inputs, y[selected], mass[selected], groups[selected], questions,
                                            expected[selected], weights[selected], equivariant=True)
            loss.backward()
            optimizer.step()
            if step % 200 == 0 or step == grouped.STEPS - 1:
                log.append(float(loss.detach()))
        path = output / f"{name}.safetensors"
        save_file(model.cpu().state_dict(), path)
        runs[name] = {"sha256": grouped.digest(path), "loss": log, "steps": grouped.STEPS,
                      "parameters": sum(parameter.numel() for parameter in model.parameters())}
    report = {"run": RUN, "seed": SEED, "device": str(device), "initialSha256": grouped.digest(initial),
              "histogram": histogram.tolist(), "changedTargets": int((soft != targets).sum()), "runs": runs}
    (output / "training.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def summary(rows):
    panels = {
        panel: {arm: grouped.score([row["predictions"][arm][index] for row in rows],
                                   [row["labels"][index] for row in rows])
                for arm in rows[0]["predictions"]}
        for index, panel in enumerate(("unseen", "seenContext", "normal"))
    }
    paired = {}
    for reference in ("initial", "augmented", "teacher", "empirical"):
        differences = []
        for row in rows:
            y = row["labels"][0]
            prior, student = (row["predictions"][name][0] for name in (reference, "student"))
            differences.append(((.5 if prior is None else prior) - y) ** 2 - ((.5 if student is None else student) - y) ** 2)
        paired[reference] = {"gain": mean(differences), "interval": grouped.confidence_interval(differences)}
    return {"panels": panels, "studentOver": paired, "wrongEvidenceChanged": sum(row["correction"]["changed"] for row in rows),
            "restored": len(rows)}


def evaluate(base, output, release, calls):
    training = json.loads((output / "training.json").read_text())
    initial = base / "equivariant.safetensors"
    assert grouped.digest(initial) == training["initialSha256"]
    paths = {"initial": initial, **{name: output / f"{name}.safetensors" for name in training["runs"]}}
    for name, fields in training["runs"].items():
        assert grouped.digest(paths[name]) == fields["sha256"]
    models = {name: trained_memory(path, "cpu").eval().requires_grad_(False) for name, path in paths.items()}
    models["teacher"] = axis.AxisAverage(models["initial"])
    rows, seal = grouped.collect(models, torch.tensor(training["histogram"]), calls, HELD, complement.CASES,
                                correction_arm="student")
    return {"run": RUN, "release": release, "training": training, "predictionSeal": seal, "summary": summary(rows),
            "conditionViews": {"student": 1, "augmented": 1, "initial": 1, "teacher": len(axis.TRANSFORMS)}, "rows": rows}


def native_provider(**request):
    return grouped.resolve(HELD, **request)


def main():
    parser = argparse.ArgumentParser()
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--train", action="store_true")
    stage.add_argument("--evaluate", action="store_true")
    stage.add_argument("--audit", type=Path)
    stage.add_argument("--stdio", action="store_true")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stdio:
        grouped.stdio(native_provider, name="Native validation axis student", structured=True, payload_model=grouped.Probe)
        return
    if args.train:
        report = train(args.base, args.weights, args.device)
    elif args.audit:
        archived = json.loads(args.audit.read_text())
        calls = dict.fromkeys(("openapi", "mcp"), lambda request: native_provider(**request))
        replay = evaluate(args.base, args.weights, archived["release"], calls)
        assert json.loads(json.dumps(replay)) == archived
        report = {"run": RUN, "verifiedPolicies": len(replay["rows"]), "predictionSeal": replay["predictionSeal"]}
    else:
        with (grouped.http_tool(native_provider, published=grouped.API, endpoint=grouped.ROUTE, structured=True) as http,
              grouped.mcp_tool(__file__, structured=True) as mcp):
            report = evaluate(args.base, args.weights, args.release, {"openapi": http, "mcp": mcp})
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
