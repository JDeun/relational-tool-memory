"""Prepare historical-only evidence and the frozen balanced training directions."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_cohort_study as training
import rtm_repair_memodaydory_probe_call as calls
from rtm_repair_memodaydory_cohort_fit import HEADS, fit

HISTORY = "5fb4e6c3cfa8744b5f78519ed2bb2a9d28d0142780fbb480380147c9dea4a6cd"
OBSERVATIONS = "b895976c783a58ad74baafcda0ff856c8c76ff1e59d900611512262f4349ee6e"
PREDICTIONS = "951e8dd1765f2e60ef61d1f418110936ebfda4e0fa4f7a3cf57c1e915c4b34ff"
LAYERS = (25, 27, 31, 42)


def arrangement():
    rng = np.random.default_rng(calls.SEED)
    flip = rng.integers(2, size=8)
    return flip, rng.permutation(32).reshape(8, 4)


def inputs(history):
    flip, layout = arrangement()
    text = []
    signs = []
    for k in layout.ravel():
        t, q, lang = int(k // 4), int(k // 2 % 2), int(k % 2)
        spec = calls.SPECS[t]
        order = [int(flip[t]), 1 - int(flip[t])]
        reports = []
        for j in order:
            past = [history[t, i, j] for i in range(2)]
            trace = "; ".join(f"{r['input']} -> {r['output']}" for r in past)
            reports.append(
                f"{spec['name']}, {spec['settings'][j]}. Past: {trace}. Now: {spec['inputs'][2]}."
            )
        if reports[0] == reports[1]:
            raise ValueError("Identical options")
        text.append([spec["questions"][q][lang], *reports])
        signs.append(
            [
                [1 if history[t, i, j]["bits"][q] else -1 for j in order]
                for i in range(2)
            ]
        )
    return {
        "text": np.asarray(text),
        "history": np.array(signs, dtype=np.int8).reshape(8, 4, 2, 2),
    }


def train(root):
    folder = root / "rtm-dory2-cohort-2a59b7b3f"
    _, (h, y, _, _) = training.load(folder, OBSERVATIONS)
    cross = io.load(folder / "predictions.json", PREDICTIONS)
    layers = []
    for j in LAYERS:
        state = h[:, training.LAYERS.index(j)].reshape(24, 8, -1)
        w = fit(state, y.reshape(24, 8))
        values = []
        for k in ("individual", "relation"):
            scores = np.stack([cross[f"c{i}_l{j}_{k}"] for i in range(3)])
            values.append(np.sqrt(np.mean(scores**2)))
        layers.append({**w, "scales": np.asarray(values)})
    return {k: np.stack([a[k] for a in layers]) for k in (*HEADS, "scales")}


def generate(folder):
    history = calls.load(folder / "history.json", HISTORY, False)
    for name, src in (("questions", inputs(history)), ("heads", train(folder.parent))):
        p = folder / (name + ".npz")
        with p.open("xb") as f:
            np.savez_compressed(f, **src)
        print(p.name, io.sha(p))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
