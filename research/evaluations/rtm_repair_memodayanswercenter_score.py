"""R9480. Evaluate language centering on the already inspected panel."""

import numpy as np
import rtm_repair_memodayanswercenter_qwen as m
import rtm_repair_memodaytwincache_data as h
import rtm_repair_memodaytwinnative_data as native
from rtm_repair_memodaytwinnative_score import contrasts, counts, gates


def report():
    old = native.read(9461)
    bank = h.read(9453)
    labels = native.focus.labels(native.read(9457)["index"]).reshape(16, 16, 2)
    scores = m.read(9479)["scores"]
    hits, contexts, split = counts(
        scores, labels, old["tick"], bank["old"], bank["truth"]
    )
    gain, ci = contrasts(contexts)
    # Reuse the very same sampled histories and contexts on the old primary.
    both = np.concatenate([contexts[:, :, :, :1], old["context"][:, :, :, :1]], axis=3)
    delta, bounds = contrasts(both)
    effect = delta[:, 0, 0, 1]
    interval = bounds[:, 0, 0, 1]
    restored = bool(old["restored"]) and np.array_equal(hits[..., :2], hits[..., 2:])
    ok = native.read(9462)["hooks"]
    effective, superior, _ = gates(gain, ci, np.zeros((2, 5), bool), restored)
    improvement = (effect >= 8) & (interval[:, 0] > 0) & restored & ok
    return {
        "run": 9480,
        "registration": m.REG,
        "sources": [m.PINS[i] for i in (9453, 9457, 9461, 9462, 9479)],
        "seed": 946101,
        "layout": "Same paired selections and contexts as R9461. Delta compares centered and raw shift on independent errors. Nominal intervals on reused data. No new speed claim.",
    }, {
        "hits": hits,
        "context": contexts,
        "split": split,
        "mean": contexts.sum(-1).mean(-1),
        "gain": gain,
        "ci": ci,
        "delta": effect,
        "interval": interval,
        "restored": np.asarray(restored),
        "improved": improvement,
        "effective": effective & ok,
        "superior": superior & ok,
    }


if __name__ == "__main__":
    m.io.save(m.file(9480, "score"), *report())
