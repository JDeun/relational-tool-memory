"""Fit and score a revisable relation memory on signed diagnostic evidence."""

import json
from collections import Counter
from hashlib import file_digest
from itertools import product

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from rtm_model.memory import Observation, RelationMemory, State
from rtm_persistent_capacity import IndependentWriter

EVIDENCE_KEYS = tuple(product((0, 1), repeat=3))
CAPABILITY = (1, 0, 0, 0)
# Two facts from the first signed attempt share one observation source.
DESCRIPTORS = tuple((*CAPABILITY, *context, 1) for context in ((1, 1), (0, 0), (1, 0)))
QUERY = (*CAPABILITY, 0, 1, 1)
ARMS = {"relational": RelationMemory, "individual": IndependentWriter}
SEED = 53701
STEPS = 800


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fit(directory, cases, *, device):
    directory.mkdir(parents=True, exist_ok=True)
    counts = Counter(cases)
    assert all(counts[key, 0] and counts[key, 1] for key in EVIDENCE_KEYS)
    raw = [(counts[key, 0], counts[key, 1]) for key in EVIDENCE_KEYS]
    target = torch.tensor([b / (a + b) for a, b in raw], dtype=torch.float32, device=device)
    mass = torch.tensor([a + b for a, b in raw], dtype=torch.float32, device=device)
    size = len(EVIDENCE_KEYS)
    values = torch.tensor(EVIDENCE_KEYS, dtype=torch.float32, device=device)
    descriptors = torch.tensor([DESCRIPTORS] * size, dtype=torch.float32, device=device)
    sources = torch.tensor([[0, 0, 1]] * size, device=device)
    source_mass = torch.tensor([[.5, .5, 1.]] * size, dtype=torch.float32, device=device)
    query = torch.tensor([[QUERY]] * size, dtype=torch.float32, device=device)
    runs = {}
    for arm, architecture in ARMS.items():
        torch.manual_seed(SEED)
        model = architecture().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        for _ in range(STEPS):
            optimizer.zero_grad(set_to_none=True)
            logits = model(descriptors, values, source_mass, sources, query)[:, 0]
            loss = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * mass).sum() / mass.sum()
            loss.backward()
            optimizer.step()
        assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model.parameters())
        filename = directory / f"{arm}.safetensors"
        save_file(model.cpu().eval().state_dict(), filename)
        runs[arm] = {"parameters": sum(param.numel() for param in model.parameters()), "loss": float(loss.detach()),
                     "sha256": digest(filename)}
    assert runs["relational"]["parameters"] == runs["individual"]["parameters"]
    report = {"counts": raw, "cases": sum(sum(pair) for pair in raw), "memory": runs, "seed": SEED, "steps": STEPS}
    (directory / "training.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def records(key):
    return [Observation(f"evidence-{index}", "witness" if index < 2 else "challenge",
                        descriptor, number, "observation" if index < 2 else "intervention")
            for index, (descriptor, number) in enumerate(zip(DESCRIPTORS, key, strict=True))]


def predictions(directory, checkpoint, *, threads):
    from rtm_model.qwen import PersistentRTM

    report = json.loads((directory / "training.json").read_text())
    empirical = {key: (yes + .5) / (no + yes + 1) for key, (no, yes) in zip(EVIDENCE_KEYS, report["counts"], strict=True)}
    models = {}
    for arm, architecture in ARMS.items():
        path = directory / f"{arm}.safetensors"
        assert digest(path) == report["memory"][arm]["sha256"]
        model = architecture().eval().requires_grad_(False)
        model.load_state_dict(load_file(path), strict=True)
        models[arm] = model
    raw = {}
    for arm, model in models.items():
        raw[arm] = {}
        for key in EVIDENCE_KEYS:
            model.restore(records(key), 1)
            value, = model.predict([QUERY])
            assert value is not None
            raw[arm][key] = value
    with torch.inference_mode():
        reader = PersistentRTM.load(checkpoint, directory / "relational.safetensors", scope="signed-route-transfer",
                                    threads=threads, warmup=False)
        query = torch.tensor([QUERY] * len(EVIDENCE_KEYS), device=reader.centers.device)
        values = torch.tensor([raw["relational"][key] for key in EVIDENCE_KEYS], device=query.device)
        qwen = dict(zip(EVIDENCE_KEYS, reader.read_qwen(query, values).tolist(), strict=True))
    return {"empirical": empirical, **raw, "qwenRelational": qwen}, models["relational"], report


def verify_correction(model, before, observed):
    earlier = records(before)
    model.restore(earlier, 1)
    expected, = model.predict([QUERY])
    state = tuple(getattr(model, f"_state_{name}").clone() for name in State._fields)
    challenge = earlier[-1]
    model.correct(Observation(challenge.identity, challenge.group, challenge.descriptor, 1 - challenge.rejected, challenge.kind))
    corrupted, = model.predict([QUERY])
    assert observed == challenge.rejected
    model.correct(challenge)
    assert model.predict([QUERY]) == [expected]
    assert all(torch.equal(value, getattr(model, f"_state_{name}")) for name, value in zip(State._fields, state, strict=True))
    return corrupted != expected
