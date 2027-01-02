"""R5758. Prepare past-only class memories, keeping evaluation labels out of the live reader."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance as cv

score = cv.score
REG = "f7ca83028a591b1a7ca982d4a8ae65d9d1c241ab"
DEST = score.path(5758, "class_inputs")
KEYS = ("run", "registration", "training", "sources", "sizes", "flows")
FLOWS = ("train", "research", "service")
SIZES = (572, 730, 739)


def build(v, prior):
    x = v["x"].reshape(len(v["y"]), 16)
    hist = cv.history(v)
    state = cv.memory(x, v["y"], hist, prior)
    end = v["start"] + v["duration"]
    restored = np.zeros_like(state["relation"])
    for i, row in enumerate(hist):
        # Corrupt all unavailable labels and reconstruct from directly filtered rows.
        eligible = end < v["start"][i]
        labels = np.where(eligible, v["y"], (v["y"] + 1) % 3)
        idx = row[row >= 0]
        events = np.eye(3)[labels[idx]]
        count = len(idx)
        expected_base = (events.sum(0) + 4 * prior) / (4 + count)
        np.testing.assert_array_equal(state["base"][i], expected_base)
        if count:
            curr = state["query"][idx]
            shift = np.roll(events, 1, axis=0)
            diff = (curr - curr.mean(axis=0)) / (4 + count)
            np.testing.assert_allclose(
                shift.T @ diff, state["rotated"][i], rtol=0, atol=1e-14
            )
            restored[i] = np.einsum("nd,nc->cd", diff, np.roll(shift, -1, axis=0))
    np.testing.assert_allclose(restored, state["relation"], rtol=0, atol=1e-14)
    return {k: state[k] for k in ("query", "base", "relation", "rotated")} | {
        "restored": restored
    }


def report():
    prior, _ = cv.inputs._training()
    doc = {
        "run": 5758,
        "registration": REG,
        "training": score.live.LOCK,
        "sources": tuple(s[2] for s in cv.replay.SOURCES),
        "flows": FLOWS,
        "sizes": SIZES,
        "prior": prior.tolist(),
        "axes": {
            "trainY": "572 training labels only",
            "relation": "chronological row, class, 16 centered contributions",
            "query": "normalized 16-vectors",
            "base": "probability over the three outcomes",
            "rotated": "labels cyclically moved on the previous observations",
            "restored": "recomputed after reverse rotation",
        },
    }
    with np.load(score.train.RAW) as t:
        training = {k: t[k] for k in ("ids", "start", "pr", "duration", "y", "x")}
    pieces = [build(training, np.full(3, 1 / 3))]
    for inputs in (cv.replay.SOURCES[:2], cv.replay.SOURCES[2:]):
        v = cv.replay.load_flow(inputs)
        chunks = []
        for n, label, _ in inputs:
            with np.load(score.path(n, label).with_suffix(".npz")) as f:
                chunks.append(f["x"])
        v["x"] = np.concatenate(chunks)
        pieces.append(build(v, prior))
    if tuple(len(z["base"]) for z in pieces) != SIZES:
        raise ValueError("Unexpected cohort lengths")
    return doc, {k: np.concatenate([part[k] for part in pieces]) for k in pieces[0]} | {
        "trainY": training["y"]
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)
