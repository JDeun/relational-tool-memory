"""Retrieval only. Replay R9064–66 with one term changed at a time."""

import json
from itertools import pairwise

import numpy as np

VARIANTS = ("full", "withoutText", "fixedOrigin", "withoutBonus")
PHASES = ("clean", "swapped", "missing", "restored")


def _bigrams(*lines):
    grams = set()
    for line in lines:
        chars = [c for c in line.lower() if c.isalnum()]
        grams.update(pairwise(chars))
    return grams


def _unit(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def _lookup(x, queries, ids, slot, centers, words, valid, origin):
    """Score the four reports against the supplied pool, without the true key."""
    if np.count_nonzero(ids == slot) != 1 or np.any(ids % 2 != slot % 2):
        raise ValueError("Expected one designated item in a single-language bank")
    bank = centers[ids]
    mean = bank.mean(axis=0)
    fixed = origin[slot % 2]
    local_cos = _unit(x - mean) @ _unit(bank - mean).T
    fixed_cos = _unit(x - fixed) @ _unit(bank - fixed).T
    overlap = np.array(
        [
            [
                2 * len(q.intersection(words[k])) / max(1, len(q) + len(words[k]))
                for k in ids
            ]
            for q in queries
        ]
    )
    lexical = 0.75 * overlap
    bonus = 0.05 * (ids == slot)
    scores = np.stack(
        (
            local_cos + lexical + bonus,
            local_cos + bonus,
            fixed_cos + lexical + bonus,
            local_cos + lexical,
        )
    )
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite retrieval scores")
    # An invalid winner causes abstention. It still competes for the margin.
    winner = ids[scores.argmax(axis=-1)]
    best_two = np.sort(scores, axis=-1)[..., -2:]
    top = best_two[..., 1]
    keep = (top >= 0.20) & (top - best_two[..., 0] >= 0.10) & valid[winner]
    return np.where(keep, winner, -1)


def _counts(selected, truth, mask):
    picks = selected[mask]
    correct = int(np.count_nonzero(picks == truth[mask, None]))
    skipped = int(np.count_nonzero(picks == -1))
    if picks.size != 128:
        raise ValueError("Expected 128 reports per subset")
    return {
        "correct": correct,
        "wrong": picks.size - correct - skipped,
        "skipped": skipped,
    }


def replay(obs, plan, raw):
    centers = np.concatenate((raw["pairs"], obs["oldpairs"])).mean(axis=1, dtype=float)
    refs = np.concatenate((raw["refs"], obs["oldrefs"]))
    valid = refs[:, 0] > refs[:, 1]
    words = [
        _bigrams(q, *pair)
        for key, examples in (("memory", "refs"), ("oldmemory", "oldtext"))
        for q, pair in zip(obs[key], obs[examples], strict=True)
    ]
    address = plan["address"]
    selected = np.empty((4, 4, 64, 4), dtype=int)
    for i in range(64):
        queries = [_bigrams(obs["questions"][i], r) for r in obs["reports"][i]]
        for phase in range(4):
            selected[phase, :, i] = _lookup(
                raw["states"][i].astype(float),
                queries,
                plan["pools"][phase, i],
                address[phase, i],
                centers,
                words,
                valid,
                obs["origin"],
            )
    np.testing.assert_array_equal(selected[:, 0], raw["chosen"][:, 0])
    np.testing.assert_array_equal(selected[0], selected[3])
    # Use the same reports in each subset across all phases, including clean.
    truth = np.arange(64)
    displaced = address[1] != truth
    if np.any(selected[2][:, displaced] == truth[displaced, None]):
        raise ValueError("Recovered an unavailable original")
    return {
        variant: {
            phase: {
                group: _counts(selected[p, v], truth, mask)
                for group, mask in (("displaced", displaced), ("intact", ~displaced))
            }
            for p, phase in enumerate(PHASES)
        }
        for v, variant in enumerate(VARIANTS)
    }


def report():
    import rtm_repair_memodayanchorvote_data as data

    return replay(*(data.read(n) for n in (9064, 9065, 9066)))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
