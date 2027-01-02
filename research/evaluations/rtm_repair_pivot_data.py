"""R6791. Extract only the question projection and previously acquired channels."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "9c038fd5af36f2b2f6e3e85ece9a6650788d9fd0"
MODELS = ("qwen", "gemma")
ARMS = (
    "internal",
    "off",
    "empty",
    "noFirst",
    "fixed",
    "episode",
    "relation",
    "bad",
    "restored",
    "soft",
    "sharp",
    "hard",
    "conditional",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-pivot-{label}.json"


DEST = file(6791, "data")


def inputs(body, display, packets):
    for key in ("family", "language"):
        np.testing.assert_array_equal(body[key], display[key])
    h = body["history"][:, :, :2].copy()
    if (
        h.shape != (2, 48, 2, 2, 16, 2, 2)
        or not np.isfinite(h).all()
        or np.abs(h.sum(-1)).max() > 1 + 1e-6
    ):
        raise ValueError("Unexpected signed evidence")
    prompt = display["full"][:48].reshape(-1)
    ids = display["heldIndex"][display["language"], 0, 0]
    np.testing.assert_array_equal(ids, display["row"][:48])
    focus = []
    for p in packets:
        features = p["features"][0, 0]
        np.testing.assert_array_equal(features[:, 0, 4:6], features[:, 1, 4:6])
        np.testing.assert_allclose(
            np.tanh(0.5 * features[:, 0, 4]), features[:, 0, 5], rtol=0, atol=1e-6
        )
        focus.append(features[:, 0, 4].astype(float))
    if (
        np.shape(focus) != (2, 48)
        or not np.isfinite(focus).all()
        or len(set(prompt)) != 96
    ):
        raise ValueError("Missing prompts or invalid focus")
    return {
        "order": np.tile([0, 1], 48),
        "prompt": prompt,
        "history": h,
        "focus": np.stack(focus),
        "family": body["family"],
        "language": body["language"],
    }


def report():
    def get(n, label):
        path = io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-{label}.json"
        return io.load(path, PINS[n])

    a = inputs(
        get(6672, "crossbody-data"),
        get(6773, "cautious-data"),
        [get(n, "cautious-apply-" + name) for n, name in enumerate(MODELS, 6777)],
    )
    return {
        "run": 6791,
        "registration": REG,
        "sources": [PINS[n] for n in (6672, 6773, 6777, 6778)],
        "models": MODELS,
        "layout": "First bilingual recovery wording. Both placements, 48 prompts. Raw signed question focus f by model and ticket. Paid history by model, ticket, strong or irregular change, population, trajectory, source and episode increment or relationship component. No clean state, gold topic or reward in the execution archive.",
    }, a


if __name__ == "__main__":
    io.save(DEST, *report())
