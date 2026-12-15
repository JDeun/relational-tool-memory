"""Read a joint distribution of consistent target policies from revisable memory."""

import json
from itertools import product

import torch
from rtm_directional_relation_write import DirectionalMemory
from rtm_function_worlds import QUERIES, descriptor
from rtm_sparse_policy_transfer import CELLS, TARGETS, EventMemory, arguments, run
from rtm_train_discovered_memory import BATCH, SEED, STEPS, SUPPORT
from torch import nn
from torch.nn import functional as F

from rtm_model.memory import CAPABILITIES, WIDTH, State, check_descriptor

TARGET_COLUMNS = [[SUPPORT.index((kind, cell, 1)) for cell in CELLS] for kind in TARGETS]
ANCHOR_QUERIES = [descriptor(kind, 0, 0, 1) for kind in TARGETS]


def possible_outcomes(anchors):
    state = torch.arange(8, device=anchors.device)
    a, b, joint = ((state >> bit) & 1 for bit in range(3))
    flips = torch.stack((torch.zeros_like(a), a, b, a ^ b ^ joint), dim=1).bool()
    return anchors.unsqueeze(-1).unsqueeze(-1).bool() ^ flips


def condition(logits, outcomes, evidence):
    outcomes = outcomes.bool()
    tables = possible_outcomes(outcomes[..., 0])
    compatible = ((tables == outcomes.unsqueeze(-2)) | ~evidence.unsqueeze(-2)).all(-1)
    return logits.masked_fill(~compatible, -torch.inf), tables


def verify_conditioning():
    cases = 0
    for anchor, local in product((0, 1), range(8)):
        known = torch.tensor([True, *(bool(local & (1 << bit)) for bit in range(3))])
        tables = possible_outcomes(torch.tensor(anchor))
        for truth in tables:
            admissible, complete = condition(torch.zeros(8), truth, known)
            expected = {i for i, row in enumerate(tables.tolist())
                        if all(row[cell] == bool(truth[cell]) for cell in CELLS if known[cell])}
            assert torch.equal(tables, complete)
            assert set(admissible.isfinite().nonzero().flatten().tolist()) == expected
            corrupted = truth ^ ~known
            assert torch.equal(condition(torch.zeros(8), corrupted, known)[0], admissible)
            marginals = (admissible.softmax(-1).unsqueeze(-1) * complete).sum(0)
            assert torch.allclose(marginals[known], truth[known].float(), atol=1e-7, rtol=0)
            cases += 1
    return cases


class JointRead:
    def __init__(self, *, relational):
        super().__init__(relational=relational)
        self.read[-1] = nn.Linear(WIDTH, 8)

    @torch.inference_mode()
    def policy_posteriors(self):
        guarded = {kind: {} for kind in TARGETS}
        conflicts = set()
        for record in self.observations:
            kind = record.descriptor[:CAPABILITIES].index(1)
            a, b, malformed = record.descriptor[CAPABILITIES:]
            if kind in guarded and malformed:
                observed = guarded[kind].setdefault(a + 2 * b, record.rejected)
                if observed != record.rejected:
                    conflicts.add(kind)
        available = [kind for kind in TARGETS if 0 in guarded[kind] and kind not in conflicts]
        if not available:
            return guarded, {}
        state = State(*(getattr(self, f"_state_{name}") for name in State._fields))
        query = self.key.weight.new_tensor([[descriptor(kind, 0, 0, 1) for kind in available]])
        logits = self.read_state(state, query)[0]
        outcomes = logits.new_tensor([[guarded[kind].get(cell, 0) for cell in CELLS] for kind in available])
        support = torch.tensor([[cell in guarded[kind] for cell in CELLS] for kind in available], device=logits.device)
        admissible, tables = condition(logits, outcomes, support)
        return guarded, dict(zip(available, zip(tables, admissible.softmax(-1), strict=True), strict=True))

    @torch.inference_mode()
    def predict(self, descriptors):
        descriptors = tuple(descriptors)
        for value in descriptors:
            check_descriptor(value)
        guarded, posteriors = self.policy_posteriors()
        forecasts = {kind: (probabilities.unsqueeze(-1) * tables).sum(-2).clamp(0, 1).tolist()
                     for kind, (tables, probabilities) in posteriors.items()}
        result = []
        for value in descriptors:
            kind = value[:CAPABILITIES].index(1)
            a, b, malformed = value[CAPABILITIES:]
            cell = a + 2 * b
            result.append(guarded[kind].get(cell, forecasts[kind][cell]) if malformed and kind in forecasts else None)
        return result


class JointPairs(JointRead, DirectionalMemory):
    pass


class JointEvents(JointRead, EventMemory):
    pass


def fit_joint(device, *, relational, labels, support, architecture):
    torch.manual_seed(SEED)
    theory = architecture(relational=relational).to(device)
    optimizer = torch.optim.AdamW(theory.parameters(), lr=.003)
    sampler = torch.Generator().manual_seed(SEED)
    query = torch.tensor(ANCHOR_QUERIES, dtype=torch.float32, device=device).expand(BATCH, -1, -1)
    inventory = torch.tensor(QUERIES, dtype=torch.float32, device=device).expand(BATCH, -1, -1)
    groups = torch.arange(len(SUPPORT), device=device).expand(BATCH, -1)
    columns = torch.tensor(TARGET_COLUMNS, device=device)
    history = []
    for update in range(STEPS):
        selected = torch.randint(len(labels), (BATCH,), generator=sampler).to(device)
        outcomes, observed = labels[selected], support[selected]
        relevant, witnesses = outcomes[:, columns], observed[:, columns]
        anchor, a, b, joint = relevant.long().unbind(-1)
        truth = (a ^ anchor) + 2 * (b ^ anchor) + 4 * (joint ^ anchor ^ a ^ b)
        optimizer.zero_grad(set_to_none=True)
        logits = theory(inventory, outcomes, observed.float(), groups, query)
        admissible, _ = condition(logits, relevant, witnesses)
        loss = F.cross_entropy(admissible.flatten(0, 1), truth.flatten())
        loss.backward()
        optimizer.step()
        if update % 150 == 0 or update == STEPS - 1:
            history.append(float(loss.detach()))
    assert all(torch.isfinite(value).all() for value in theory.parameters())
    return theory.eval().cpu().requires_grad_(False), history


if __name__ == "__main__":
    report = run(arguments(), run_id=468, architectures=(JointPairs, JointEvents), fit_model=fit_joint, split="joint-physical")
    if "scores" in report:
        all_scores = report["scores"]["all"]
        gain = all_scores["previous"] - all_scores["pairs"]
        report.update(gainAgainstR467=gain, readoutImproved=gain >= .02, conditioningCases=verify_conditioning())
    print(json.dumps(report, indent=2, sort_keys=True))
