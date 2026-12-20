"""R6111/12. Route before the frozen final MLP and replay restored evidence."""

import sys
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_fresh_run as runner
import torch

REG = "5e2a084198130cd667535e27cf1ea9de2ad997d2"
SOURCE = "e7fb7c2a654b844e29d0bdc26bed47bcbfe17e68464bddc688d67c4b4f925cde"
fit = runner.fit


def matches(history, queries):
    return np.asarray(
        [
            [
                [
                    SequenceMatcher(None, str(text), str(h), autojunk=False).ratio()
                    for h in old
                ]
                for text in query
            ]
            for old, query in zip(history, queries, strict=True)
        ]
    )


def route(similarity, projection):
    if (
        similarity.shape != (*projection.shape, 2)
        or not np.isfinite(similarity).all()
        or not np.isfinite(projection).all()
        or (abs(projection) > 1).any()
        or not ((similarity >= 0) & (similarity <= 1)).all()
    ):
        raise ValueError("Two similarities and a bounded projection required")
    delta = similarity[..., 0] - similarity[..., 1]
    # The difference of two rounded SequenceMatcher ratios can fall just
    # below the inclusive cutoff (e.g. 1.0 minus 0.9). Only absorb roundoff.
    threshold = 0.1 - 2 * np.finfo(np.float64).eps
    allow = (similarity.max(-1) >= 0.8) & (abs(delta) >= threshold)
    joint = (delta * projection > 0) & (abs(projection) >= 0.1)
    return np.where(allow, 1 + joint.astype(np.int8), 0).astype(np.int8)


def mask(signal, mode):
    return signal * torch.from_numpy(mode.ravel()[:, None] > np.arange(2))


def routed(
    a, rows, index, inverse, w, general, signals, broken, restored, directions, logits
):
    texts = a["messages"]
    start = perf_counter()
    sim = matches(texts[:, :2], texts[:, 2:])
    lex_time = perf_counter() - start
    np.testing.assert_array_equal(sim[:, :, 0] - sim[:, :, 1], a["episode"])
    modes = []
    states = []
    scores = []
    latencies = []
    for signal, orient in ((signals, sim), (broken, sim[..., ::-1]), (restored, sim)):
        start = perf_counter()
        mode = route(orient, signal[:, 1].numpy().reshape(12, 4))
        filtered = mask(signal, mode)
        h, y = w.read(fit.inputs(w, filtered, directions))
        latencies.append(perf_counter() - start)
        states.append(h.numpy())
        scores.append(y.numpy())
        modes.append(mode)
    np.testing.assert_array_equal(modes[0], modes[1])
    np.testing.assert_array_equal(states[0], states[-1])
    np.testing.assert_array_equal(scores[0], scores[-1])
    reference = logits.numpy()[np.array([3, 1, 0])[modes[0].ravel()], np.arange(48)]
    np.testing.assert_allclose(scores[0], reference, atol=1e-5, rtol=0)
    # Separate check with no hand-supplied error or active signal.
    questions = fit.ordinary.prompts()[:, 0].reshape(12, 2)
    ordinary_sim = matches(texts[:, :2], questions)
    idx = np.concatenate([index[:, :2], inverse[144:].reshape(12, 2, 2)], axis=1)
    features = {"episode": ordinary_sim[..., 0] - ordinary_sim[..., 1]}
    gz = torch.from_numpy(fit.memory(features, rows, idx)).float()
    gm = route(ordinary_sim, gz[:, 1].numpy().reshape(12, 2))
    gu = fit.inputs(general, mask(gz, gm), directions)
    general_y = general.read(gu)[1]
    return {
        "selectTime": latencies,
        "similarityTime": lex_time,
        "selectLayout": "Off, episode, joint modes 0, 1, 2. Routed final MLP, reversed and restored. Additional ordinary routing on full question text, two questions per pair.",
    }, {
        "mode": modes[0],
        "similarity": sim,
        "selectedStates": np.stack(states),
        "selectedScores": np.stack(scores),
        "ordinaryMode": gm,
        "ordinarySim": ordinary_sim,
        "ordinaryRouted": general_y.numpy(),
    }


if __name__ == "__main__":
    runner.run(
        sys.argv[1],
        *(Path(x) for x in sys.argv[2:]),
        start_id=6111,
        tag="select",
        registration=REG,
        source=SOURCE,
        extra=routed,
    )
