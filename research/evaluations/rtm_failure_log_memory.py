"""R5813. Form episode and relation writes from real, paired diagnostic records."""

import numpy as np
import rtm_regex_alert as io

REG = "e6586e752016a5ba4183b0f3361a4d704c6aecd6"
SOURCE = (
    "c9b087ec67e998e26a7fe9b6ab4739a69662239ca166e0ef8bbf8919453e0781",
    "4d135cad34ff9f0cb0b1d62a75939704173f44c5b32c771d7b98226cf9d18a8e",
)
NAMES = ("qwen", "gemma")
ARMS = (
    "interaction",
    "both",
    "episode",
    "relation",
    "noWrite",
    "input",
    "inputBoth",
    "product",
    "concat",
    "separate",
    "silent",
)
DEST = io.ROOT / "rtm-autoresearch-5813-failure-log-memory.json"


def unit(x):
    scale = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)


def memory(x):
    if (
        x.shape[:2] != (16, 2)
        or x.ndim != 3
        or x.dtype.kind != "f"
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite two-order MLP inputs")
    n, orders, _ = x.shape
    nearest = np.empty((n, orders), dtype=np.int64)
    e, r = np.empty_like(x), np.empty_like(x)
    for i in range(n):
        allowed = np.flatnonzero(np.arange(8) // 2 != i // 2)
        library = x[allowed]
        similarity = (unit(library) * unit(x[i])).sum(-1)
        nearest[i] = allowed[similarity.argmax(0)]
        retrieved = x[nearest[i], np.arange(orders)]
        difference = (library[1::2] - library[::2]).mean(0)
        scale = 0.1 * np.linalg.norm(x[i], axis=-1, keepdims=True)
        e[i] = scale * unit(retrieved - library.mean(0))
        r[i] = scale * unit(difference)
    return e, r, nearest


def ridge(features):
    if (
        features.ndim != 3
        or features.shape[:2] != (16, 2)
        or not np.isfinite(features).all()
    ):
        raise ValueError("Expected one vector per prompt")
    z = unit(features - features[:8].mean(0))
    labels = np.tile([-1.0, 1.0], 4)
    scores = []
    for j in range(2):
        kernel = z[:, j] @ z[:8, j].T
        a = np.linalg.solve(kernel[:8] + 0.1 * np.eye(8), labels)
        scores.append(kernel @ a)
    s = np.stack(scores, axis=-1)
    return s, np.exp(-np.logaddexp(0.0, -2 * s.mean(-1)))


def order():
    # Only the evaluator needs the inverse permutation of held-out rows.
    return np.r_[
        np.arange(8), 8 + np.random.Generator(np.random.PCG64(581301)).permutation(8)
    ]


def report():
    import rtm_failure_log_prompt as prompts

    arrays = {}
    for j, name in enumerate(NAMES):
        path = DEST.with_name(f"rtm-autoresearch-{5809 + j}-failure-log-{name}.json")
        rows = io.load(path, SOURCE[j])
        x = rows["mlpInput"][np.argsort(prompts.order())][order()].astype(float)
        e, r, n = memory(x)
        for a in (e, r):
            np.testing.assert_allclose(
                np.linalg.norm(a, axis=-1),
                0.1 * np.linalg.norm(x, axis=-1),
                atol=1e-12,
                rtol=0,
            )
        if (n[:8] // 2 == np.arange(8)[:, None] // 2).any():
            raise ArithmeticError("Self retrieval")
        arrays[name] = x
    return (
        {
            "run": 5813,
            "registration": REG,
            "sources": SOURCE,
            "arms": ARMS,
            "axes": "model name -> row,order,coordinate; 4 development pairs in off/on order then 8 shuffled evaluation rows",
        },
        arrays,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
