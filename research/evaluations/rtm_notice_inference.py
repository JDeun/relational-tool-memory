"""R791. Matched LM passes with a source notice and optional relation memory."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import rtm_relation_subspace as projection
import torch

from rtm_model.revision_evidence import digest

cross, hidden, fresh = projection.cross, projection.hidden, projection.fresh
ROOT = Path("research/results")
MODELS = ("olmo-1b", "qwen-2b")
NOTES = {
    747: (
        ("The archive entry came from this deployment.", "The archive entry came from a different deployment."),
        ("This deployment produced the stored trace.", "Another deployment produced the stored trace."),
    ),
    756: (
        (
            "The saved run and the current service share a deployment.",
            "The saved run and the current service use separate deployments.",
        ),
        (
            "The logged instance matches the active deployment.",
            "The logged instance does not match the active deployment.",
        ),
    ),
    786: (
        (
            "The current deployment is the one named in the incident record.",
            "The current deployment is not the one named in the incident record.",
        ),
        (
            "The previous event was captured here, on this deployment.",
            "The previous event was captured elsewhere, outside this deployment.",
        ),
    ),
}


def prompt(ctx, note, reverse=False):
    answers = "A. Yes\nB. No" if reverse else "A. No\nB. Yes"
    return (
        f"Tool review. Execution route {ctx // 2}. Request group {ctx % 2}.\n"
        f"Archive notice: {note}\n"
        "According to the notice, was the record from the current deployment?\n"
        f"{answers}\nAnswer:"
    )


def first_only(rows):
    assert len(rows) == 3072
    return [row for i, row in enumerate(rows) if i % 16 < 2]


def inputs():
    masses = ROOT / "rtm-autoresearch-789-masses.json.gz"
    ref = json.loads((ROOT / "rtm-autoresearch-789-conditional.json").read_bytes())
    assert hidden.sha256_file(masses) == ref["sha256"]
    archive = fresh.read(masses)
    rows = []
    for run, pairs in NOTES.items():
        doc = archive[str(run)]
        assert doc["source"] == ref["cohorts"][str(run)]["seal"]
        for j, scope in enumerate(doc["mass"]):
            # Use both formulations equally across conditions, never select by provenance.
            wording = pairs[j // 8 % 2]
            for path in scope:
                for i, case in enumerate(path[:8]):
                    mass = [v for branch in case for cause in branch for v in cause] + [0.0] * 4
                    assert len(mass) == 16 and min(mass) >= 0 and abs(sum(mass) - 1) < 1e-10
                    for note in wording:
                        rows.append([doc["ctx"][j][i], note, mass])
    assert len(rows) == 3072
    return rows


@torch.inference_mode()
def infer(args):
    content = fresh.read(args.input)
    assert set(content) == {"rows"}
    rows = content["rows"]
    assert len(rows) == 3072
    if args.reverse_first:
        rows = first_only(rows)
    runtime, bridge = hidden.load_runtime(args)
    ref = fresh.read(args.reuse)
    assert ref["model"] == args.model and ref["bridge"] == hidden.sha256_file(args.bridge)
    assert ref["calibration"]["inputs"] == digest(projection.calibration_rows())
    basis = torch.tensor(ref["calibration"]["basis"], dtype=torch.float32, device=runtime.device)
    assert basis.shape == (runtime.hidden_size, 16)
    bridge.projection[:, 16:32].copy_(projection.reshape(bridge.projection[:, 16:32]))
    public = json.loads(args.public.read_bytes())["public"]
    before = list(cross.ordinary_logits(runtime, public, 16, add_special_tokens=True))
    groups = defaultdict(list)
    for i, (ctx, note, mass) in enumerate(rows):
        assert ctx in range(4) and len(mass) == 16 and min(mass) >= 0 and abs(sum(mass) - 1) < 1e-10
        groups[(ctx, note)].append(i)
    # Keeping prompts identical within a batch prevents other candidates changing padding.
    proof = {
        "model": args.model,
        "bridge": ref["bridge"],
        "report": hidden.sha256_file(args.report),
        "public": hidden.sha256_file(args.public),
        "basis": digest(ref["calibration"]),
        "input": digest(rows),
        "on": [None] * len(rows),
        "off": [None] * len(rows),
    }
    if args.reverse_first:
        proof["prompts"] = digest([prompt(c, n, True) for c, n, _ in rows])
    states = []

    def capture(_module, values):
        states.append((values[0][:, -1].float() @ basis).cpu())

    with runtime.model.get_output_embeddings().register_forward_pre_hook(capture):
        for (ctx, note), indices in groups.items():
            for batch_ids in cross.chunks(indices, 16):
                batch = runtime.batch([prompt(ctx, note, args.reverse_first)] * len(batch_ids))
                mass = torch.tensor([rows[i][2] for i in batch_ids], dtype=torch.float32, device=runtime.device)
                cues = torch.full((len(batch_ids),), ctx % 2, device=runtime.device)
                memory = cross.joint_hypothesis_vectors(mass, cues)
                for mode in ("off", "on"):
                    logits = runtime.odds(batch, bridge if mode == "on" else None, memory).cpu()
                    assert len(states) == 1
                    values = torch.cat((logits[:, None], states.pop()), 1)
                    assert torch.isfinite(values).all()
                    for i, v in zip(batch_ids, values.tolist(), strict=True):
                        proof[mode][i] = v
    after = cross.ordinary_logits(runtime, public, 16, add_special_tokens=True)
    proof["ordinary"] = cross.ordinary_metrics(runtime, zip(before, after, strict=True))
    assert all(v is not None for name in ("on", "off") for v in proof[name])
    fresh.write(args.output, proof)
    print(args.model, len(rows), len(groups))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("prepare").add_argument("output", type=Path)
    q = sub.add_parser("infer")
    for key in ("input", "checkpoint", "bridge", "report", "reuse", "public", "output"):
        q.add_argument("--" + key, type=Path, required=True)
    q.add_argument("--reverse-first", action="store_true")
    q.add_argument("--device", default="cuda")
    q.add_argument("--model", choices=MODELS, required=True)
    args = p.parse_args()
    if args.mode == "prepare":
        fresh.write(args.output, {"rows": inputs()})
    else:
        infer(args)


if __name__ == "__main__":
    main()
