"""R5674–76. Replay original, expanded, and corrected source bindings."""

from dataclasses import replace
from itertools import product

import rtm_carry_online_budget_confirmation_source_binding_channels as binding
import torch

from rtm_model.memory import Observation, State

LAYOUTS = ("base", "duplicate", "expanded", "corrupt", "restored")
CASES = binding.CASES
SWAP = tuple(CASES.index((k, a, r ^ 1, c)) for k, a, r, c in CASES)
SHAM = tuple(CASES.index((k, a ^ 1, r, c)) for k, a, r, c in CASES)


def _duplicate(records):
    extra = tuple(
        replace(row, identity="copy-" + row.identity)
        for row in records
        if row.group == "A"
    )
    if len(extra) != 2:
        raise ValueError("Expected two A records")
    return (*records, *extra)


def _expand(records, k, r):
    # Keep IDs tied to observed condition and rejection, just as for A and B.
    extra = tuple(
        Observation(
            f"de{profile}{rejected}",
            "DE"[rejected ^ (profile * r)],
            binding.descriptor(k, profile),
            rejected,
        )
        for profile, rejected in product(range(2), repeat=2)
    )
    return (*records, *extra)


def _close(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=1e-10)


def _correct(model, records, counterpart, query):
    model.replace_observations(records)
    stored = [getattr(model, "_state_" + name).clone() for name in State._fields]
    before = model.predict([query])
    replacements = []
    for row in records:
        if row.descriptor[4] == 1:
            changed = replace(row, group={"A": "B", "B": "A"}[row.group])
            model.correct(changed)
            replacements.append(row)
    corrupt = model.observations
    if len(replacements) != 2 or corrupt != counterpart:
        raise ArithmeticError("Incorrect A1/B1 relinking")
    changed = model.predict([query])
    for row in replacements:
        model.correct(row)
    restored = model.observations
    if restored != records or model.predict([query]) != before:
        raise ArithmeticError("Prediction or named observation failed to restore")
    for name, original in zip(State._fields, stored, strict=True):
        if not torch.equal(getattr(model, "_state_" + name), original):
            raise ArithmeticError("Memory state failed to restore")
    return corrupt, restored, (before[0], changed[0])


@torch.no_grad()
def inputs(data, seed_index):
    """Return two independent decoder inputs and original probabilities by layout."""
    base = binding.channels(data, seed_index)
    model = binding.load(data, seed_index)
    records = [binding.observations(*case) for case in CASES]
    queries = [binding.descriptor(k, 1) for k, _, _, _ in CASES]
    duplicates = [_duplicate(rows) for rows in records]
    expanded = [_expand(records[i], k, r) for i, (k, _, r, _) in enumerate(CASES)]
    for i, rows in enumerate(expanded):
        flipped = tuple(
            replace(row, group={"A": "B", "B": "A", "D": "E", "E": "D"}[row.group])
            if row.descriptor[4] == 1
            else row
            for row in rows
        )
        if flipped != expanded[SWAP[i]]:
            raise ArithmeticError("Expanded binding did not swap both source pairs")
    corrupt, restored, trace = zip(
        *(
            _correct(model, rows, records[SWAP[i]], queries[i])
            for i, rows in enumerate(records)
        ),
        strict=True,
    )
    panels = [base] + [
        binding._read(model, rows, queries, require_support=True)
        for rows in (duplicates, expanded, corrupt, restored)
    ]
    experience, relation, logits = (torch.stack(v) for v in zip(*panels, strict=True))
    original = logits.sigmoid()
    for values in (experience, relation, original):
        _close(values[1], values[0])
        _close(values[3], values[0, SWAP])
        if not torch.equal(values[4], values[0]):
            raise ArithmeticError("Restored read differs from the original")
    _close(original[[0, 3]].T, original.new_tensor(trace))

    q = experience.new_tensor(queries)
    for layout in (0, 2):
        for index in (SWAP, SHAM):
            _close(experience[layout], experience[layout, index])
            joined = torch.cat((q, experience[layout], relation[layout, index]), dim=1)
            transplanted = model.read(joined).squeeze(1).sigmoid()
            _close(transplanted, original[layout, index])
        _close(relation[layout], relation[layout, SHAM])
        _close(original[layout], original[layout, SHAM])
    return experience, relation, original
