"""Train on seven tools at a time. Never open previously tested target calls."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_recap_collect as collect
from rtm_repair_memodaydory_null_audit import row_order
from rtm_repair_memodaydory_recap_fit import fold
from rtm_repair_memodaydory_recap_prepare import HISTORY, arrangement, history, render


def order(states, margins, rows, flip, layout):
    # Index by tool, then observation, question, language, displayed setting.
    p = row_order(layout)
    width = states.shape[-1]
    base = np.stack([panel.ravel()[p] for panel in margins], axis=1)
    layers = []
    for j in range(len(collect.LAYERS)):
        blocks = [panel[:, j].reshape(64, width)[p] for panel in states]
        layers.append(np.stack(blocks, axis=1).reshape(8, 16, width))
    truth = np.empty((8, 2, 2, 2, 2), dtype=bool)
    for t, i, q, lang, k in np.ndindex(truth.shape):
        truth[t, i, q, lang, k] = rows[t, i, k ^ int(flip[t])]["bits"][q]
    return np.stack(layers), base.reshape(8, 16), truth.reshape(8, 16)


def inputs(folder, seal):
    rows = history(folder.parent)
    if io.sha(folder / "questions.npz") != collect.QUESTIONS or not np.array_equal(
        collect.text_only(folder / "questions.npz"), render(rows)
    ):
        raise ValueError("Wrong text panel")
    path = folder / "recap.json"
    raw = io.load(path, seal)
    config = json.loads(path.read_text())
    if not config.pop("torch") or config != {
        **collect.expected(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Collector mismatch")
    specs = {
        "states": (np.float32, (2, 8, 7, 8, 3072)),
        "margin": (np.float32, (2, 8, 8)),
        "lengths": (np.int64, (2, 8, 8)),
    }
    if (
        set(raw) != set(specs)
        or any(
            raw[k].shape != s or raw[k].dtype != t or not np.isfinite(raw[k]).all()
            for k, (t, s) in specs.items()
        )
        or raw["lengths"].min() < 1
    ):
        raise ValueError("Unexpected state archive")
    return (*order(raw["states"], raw["margin"], rows, *arrangement()), raw["lengths"])


def stack(items):
    return {k: np.stack([x[k] for x in items]) for k in items[0]}


def predict(h, y):
    return stack([stack([fold(block, y, i) for i in range(8)]) for block in h])


def meta(seal):
    return {
        "registration": collect.REG,
        "history": HISTORY,
        "states": seal,
        "layers": list(collect.LAYERS),
        "trainingOnly": True,
        "primary": 27,
    }


def train(folder, seal):
    h, _, y, _ = inputs(folder, seal)
    io.save(folder / "predictions.json", meta(seal), predict(h, y))


def majority(y):
    return np.stack(
        [np.full(y.shape[1], y[np.arange(8) != i].mean() > 0.5) for i in range(8)]
    )


def compare(predictions, truth, candidate):
    hit = {k: v == truth for k, v in predictions.items()}

    def describe(good):
        by = good.sum(axis=1)
        by_input = good.reshape(8, 2, -1).sum(axis=(0, 2))
        by_q = good.reshape(8, 2, 2, -1).sum(axis=(0, 1, 3))
        by_lang = good.reshape(8, 2, 2, 2, -1).sum(axis=(0, 1, 2, 4))
        return {
            "hits": int(by.sum()),
            "byTool": by.tolist(),
            "omissions": (by.sum() - by).tolist(),
            "byInput": by_input.tolist(),
            "byQuestion": by_q.tolist(),
            "byLanguage": by_lang.tolist(),
            "gains": int((hit[candidate] & ~good).sum()),
            "losses": int((~hit[candidate] & good).sum()),
        }

    arms = {k: describe(v) for k, v in hit.items()}
    others = [v for k, v in arms.items() if k != candidate]
    d = arms[candidate]["hits"] - max(v["hits"] for v in others)
    gaps = np.subtract(
        arms[candidate]["omissions"], np.max([v["omissions"] for v in others], axis=0)
    )
    return {
        "arms": arms,
        "fullGap": d,
        "omissionGaps": gaps.tolist(),
        "passes": bool(d > 0 and gaps.min() > 0),
    }


def metrics(data, base, y):
    result = {}
    same = y[:, ::2] == y[:, 1::2]

    def eq(bits):
        return bits[:, ::2] == bits[:, 1::2]

    def controls(labels):
        return {
            "majority": majority(labels),
            "positive": np.ones_like(labels),
            "negative": np.zeros_like(labels),
        }

    for i, j in enumerate(collect.LAYERS):
        answer = data["individual"][i] > 0
        relation = data["relation"][i] > 0
        result[j] = {
            "individual": compare(
                {**controls(y), "full": base, "head": answer}, y, "head"
            ),
            "relation": compare(
                {
                    **controls(same),
                    "full": eq(base),
                    "individual": eq(answer),
                    "head": relation,
                },
                same,
                "head",
            ),
            "abstainingHeads": {
                k: int((data[k][i] == 0).all(axis=1).sum()) for k in ("w", "r")
            },
        }
    return result


def audit(folder, seal, commitment):
    h, m, y, lengths = inputs(folder, seal)
    p = folder / "predictions.json"
    raw = io.load(p, commitment)
    if json.loads(p.read_text()) != {
        **meta(seal),
        "raw": io.sha(p.with_suffix(".npz")),
    }:
        raise ValueError("Wrong prediction setup")
    fresh = predict(h, y)
    if set(raw) != set(fresh) or any(
        raw[k].shape != v.shape
        or raw[k].dtype != v.dtype
        or raw[k].tobytes() != v.tobytes()
        for k, v in fresh.items()
    ):
        raise ArithmeticError("Weights or predictions changed")
    results = metrics(raw, m > 0, y)
    return {
        **meta(seal),
        "predictions": commitment,
        "scores": results,
        "tokens": int(lengths.sum()),
        "padded": int(lengths.max(axis=2).sum() * 8),
        "passes": results[27]["relation"]["passes"],
        "adoption": False,
    }


if __name__ == "__main__":
    mode, path, *args = sys.argv[1:]
    if mode == "train":
        train(Path(path), *args)
    elif mode == "score":
        print(json.dumps(audit(Path(path), *args), sort_keys=True, allow_nan=False))
    else:
        raise ValueError("Unknown study mode")
