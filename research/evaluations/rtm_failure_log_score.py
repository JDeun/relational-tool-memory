"""R5811. Test independent interpretation of failure logs and the decision value of the resulting evidence."""

import json

import numpy as np
import rtm_failure_log_prompt as inputs
import rtm_failure_log_risk as economics
import rtm_regex_alert as io

REG = "9e2a9f9cbcb5734fba7bd44adf19e073452a9d86"
LOCKS = (
    "c9b087ec67e998e26a7fe9b6ab4739a69662239ca166e0ef8bbf8919453e0781",
    "4d135cad34ff9f0cb0b1d62a75939704173f44c5b32c771d7b98226cf9d18a8e",
)
PROMPTS = "16e1bdd7f6c3c77aa0c0b8e3cd97e6f20af9b3fa9f873778f36d7401e637a97f"
DEST = io.ROOT / "rtm-autoresearch-5811-failure-log-score.json"
NAMES = ("qwen", "gemma")
ARMS = (
    "balanced",
    "ignore",
    "reversed",
    "firstA",
    "firstB",
    "trigram",
    "centroid",
    "ideal",
)


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def features(rows, inverse):
    logits = rows["logits"].astype(float)
    if logits.shape != (16, 2, 2):
        raise ValueError("Invalid option logits")
    gap = (logits[:, :, 0] - logits[:, :, 1]) * np.array([1.0, -1.0])
    # Inference uses the shuffled order. Only scoring restores setting order.
    s = gap[inverse].reshape(8, 2, 2)
    h = rows["hidden"].astype(float)
    z = (h / np.linalg.norm(h, axis=-1, keepdims=True)).mean(axis=1)
    if not np.isfinite(z).all():
        raise ArithmeticError("Invalid diagnostic embedding")
    return s, z[inverse].reshape(8, 2, -1)


def read(name, number, lock, inverse):
    f = DEST.with_name(f"rtm-autoresearch-{number}-failure-log-{name}.json")
    rows = io.load(f, lock)
    meta = json.loads(f.read_text())
    if (
        meta["name"] != name
        or meta["registration"] != inputs.REG
        or meta["source"] != PROMPTS
        or meta["ordinary"] != [6, 0]
    ):
        raise ValueError("Invalid reader registration")
    cap = meta["softcap"]
    projected = rows["projected"]
    logits = projected if not cap else cap * np.tanh(projected / cap)
    np.testing.assert_allclose(rows["logits"], logits, rtol=0, atol=1e-3)
    if (
        rows["tokens"].size != rows["lengths"].sum()
        or sum(k for k, _ in meta["batches"]) != 32
    ):
        raise ValueError("Incomplete prompts")
    return features(rows, inverse)


def candidates(scores, h, char):
    p = sigmoid(scores.mean(-1))
    return np.stack(
        (
            p,
            np.full_like(p, 0.5),
            1 - p,
            sigmoid(scores[..., 0]),
            sigmoid(scores[..., 1]),
            char,
            economics.centroid(h),
            np.tile([0.0, 1.0], (8, 1)),
        )
    )


def evaluate(prob):
    if prob.shape != (2, len(ARMS), 8, 2):
        raise ValueError("Expected both settings of eight implementations")
    stats = economics.assess(prob, 0.25)
    independent = economics.assess(prob, 0.5)
    np.testing.assert_array_equal(stats["actions"], independent["actions"])
    test = stats["risk"][:, :, 4:].mean(-1)
    gain = test[:, 1:2] - test
    null = independent["risk"][:, :, 4:].mean(-1)
    labels = np.array([False, True])
    correct = (prob[:, :, 4:, :] > 0.5) == labels
    ordered = prob[:, :, 4:, 1] > prob[:, :, 4:, 0]
    paired = ordered.sum(-1)
    agreement = ((prob[:, 3, 4:] > 0.5) == (prob[:, 4, 4:] > 0.5)).mean(axis=(1, 2))
    passed = (gain[:, 0] >= 0.001) & (paired[:, 0] >= 3)
    return {
        **stats,
        "test": test,
        "gain": gain,
        "independent": null,
        "byToolIndependent": independent["risk"],
        "correct": correct,
        "ordered": ordered,
        "paired": paired,
        "agreement": agreement,
        "passed": passed,
    }


def report():
    prompts = io.load(inputs.DEST, PROMPTS)
    examples = io.load(inputs.prior.DEST, inputs.SOURCE)
    inverse = np.argsort(inputs.order())
    text = prompts["messages"][inverse].reshape(8, 2)
    np.testing.assert_array_equal(text, examples["messages"])
    char = economics.centroid(economics.char_features(text))
    predictions = []
    gaps = []
    for i, name in enumerate(NAMES):
        scores, h = read(name, 5809 + i, LOCKS[i], inverse)
        predictions.append(candidates(scores, h, char))
        gaps.append(scores)
    p = np.stack(predictions)
    stats = evaluate(p)
    for j, k in ((1, "blind"), (-1, "informed")):
        np.testing.assert_allclose(
            stats["test"][:, j], examples["mass"] @ examples[k], rtol=0, atol=1e-12
        )
    return (
        {
            "run": 5811,
            "registration": inputs.REG,
            "lock": REG,
            "sources": LOCKS,
            "models": NAMES,
            "arms": ARMS,
            "tools": inputs.prior.logs.NAMES,
            "held": list(inputs.prior.logs.NAMES[4:]),
            "test": stats["test"].tolist(),
            "gain": stats["gain"].tolist(),
            "passed": stats["passed"].tolist(),
            "axes": "prob=model,arm,implementation,mode; scores=model,implementation,mode,order; risk=model,arm,implementation; test averages four held tools; actions append mode,history group; independent uses actual flip .5 with predictions unchanged",
        },
        {"prob": p, "scores": np.stack(gaps), **stats},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
