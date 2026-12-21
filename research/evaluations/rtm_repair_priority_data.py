"""R6428. Change the questions only, with six independent neutral prompts."""

import numpy as np
import rtm_repair_reweight_data as prior

io = prior.io
PINS = prior.PINS
REG = "49d4405e340cd9e75e54cc7c4706d210ebe9a2da"
EARLY = "Which behavior should the team check first?"
LATE = "Which behavior should the team check later?"
NOTE = "Both checks are pending. No priority has been assigned."


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-priority-{label}.json"


DEST = file(6428, "data")


def replace(x, old, new):
    if not (np.char.count(x, old) == 1).all():
        raise ValueError("Question not uniquely identifiable")
    changed = np.char.replace(x, old, new)
    np.testing.assert_array_equal(np.char.replace(changed, new, old), x)
    return changed


def report():
    a = io.load(prior.DEST, PINS[6413])
    base = prior.base
    original = np.array([base.notice.prompts(f, NOTE, base.tools) for f in range(6)])
    neutral = np.stack([replace(original, base.dev.ASK, q) for q in (EARLY, LATE)])
    current = replace(a["current"], base.dev.ASK, EARLY)
    defer = replace(a["defer"], base.dev.SKIP, LATE)
    np.testing.assert_array_equal(replace(current, EARLY, LATE), defer)
    return {
        "run": 6428,
        "registration": REG,
        "source": PINS[6413],
        "layout": "Original cases and order. Check first and check later questions. Neutral prompts indexed by question, family and display order. No current key.",
    }, {**a, "current": current, "defer": defer, "neutral": neutral}


if __name__ == "__main__":
    io.save(DEST, *report())
