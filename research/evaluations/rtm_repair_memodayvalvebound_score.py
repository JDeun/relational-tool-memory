"""R8902. Exact policy-level error placement bounds and a trust-based filter."""

import numpy as np
import rtm_repair_memodayvalve_data as valve
import rtm_repair_memodayvalvebound_data as data
from rtm_repair_memodayonestate_score import _codes

SEED = 890101
CONTROLS = (2, 0, 6, 4)


def bounds(correct, wrong):
    """Extrema of the signed hit advantage for k correct sources on the last axis."""
    if correct.shape != wrong.shape or not correct.shape or not correct.shape[-1]:
        raise ValueError("Expected paired differences on a nonempty policy axis")
    n = correct.shape[-1]
    gain = np.sort(correct - wrong, axis=-1)
    start = wrong.sum(-1, keepdims=True)

    def curve(values):
        return np.concatenate((start, start + values.cumsum(-1)), axis=-1)

    def sustained(values):
        # After the final failure every larger budget gains at least one hit.
        return np.where(values < 1, np.arange(n + 1) + 1, 0).max(-1)

    minimum = curve(gain)
    maximum = curve(gain[..., ::-1])
    expected = start + (gain.sum(-1, keepdims=True) * np.arange(n + 1)) / n
    return {
        "minimum": minimum,
        "maximum": maximum,
        "expected": expected,
        "expectedK": sustained(expected),
        "worstK": sustained(minimum),
    }


def _paired(diffs, draws):
    """Use common family draws and retain the original mixing probabilities."""
    families = diffs.reshape(2, -1, 32, 2).sum(-1)
    sampled = families[:, :, draws].sum(-1) / 256
    ci = np.moveaxis(np.quantile(sampled, (0.025, 0.975), axis=-1), 0, -1)
    return families.sum(-1) / 256, ci


def _adaptive(lock, selected, target, raw, draws):
    decision = _codes(lock["apply"], (64,), 2)
    confidence = lock["confidence"]
    if (
        confidence.shape != (64,)
        or confidence.dtype.kind != "f"
        or not np.isfinite(confidence).all()
        or ((confidence < 0) | (confidence > 1)).any()
        or not np.array_equal(decision, confidence >= 2 / 3)
    ):
        raise ValueError("Expected locked decisions at the two-thirds cutoff")
    uniform = np.asarray(lock["uniform"])
    if uniform.shape != () or uniform != decision.mean():
        raise ValueError("Uniform route must preserve the filter quota")
    weight = np.stack([decision, np.full(64, uniform), np.ones(64), np.zeros(64)])

    def mix(values):
        # Paths enter filtered first, plain second. Keep all requests together.
        return weight * values[:, :1] + (1 - weight) * values[:, 1:]

    reference = selected[:, :, [5, 2]].transpose(0, 2, 1, 3)
    diagnostic = mix((reference == target).sum(3))
    hits = diagnostic.sum(2)
    delta, ci = _paired(diagnostic[:, :1] - diagnostic[:, 1:], draws)
    shape = (2, 5, 64, 4)
    timed = _codes(np.stack([r["timedPred"] for r in raw]), shape, 2)[:, [2, 1]]
    wall = np.stack([r["wallMs"] for r in raw])
    if wall.shape != shape or not np.isfinite(wall).all() or (wall <= 0).any():
        raise ValueError("Expected positive times for all sequential requests")
    ms = mix(wall[:, [2, 1]].sum(-1, dtype=np.float64)).sum(2)
    timed_hits = mix((timed == target).sum(3)).sum(2)
    return {
        "hits": hits,
        "timedHits": timed_hits,
        "wallMs": ms,
        "goodput": 1000 * timed_hits / ms,
        "drift": (timed != reference).sum((2, 3)),
        "adaptiveDelta": delta,
        "adaptiveCI": ci,
        "adaptivePass": ((hits[:, :1] >= hits[:, 1:] + 4) & (ci[..., 0] > 0)).all(1),
    }


def summarize(lock, pred, choice, truth, raw):
    pred = _codes(pred, (2, 64, 10, 2, 4), 2)
    choice = _codes(choice, (64,), 2)
    source = _codes(truth["source"], (64,), 2)
    target = _codes(truth["target"], (64, 4), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    np.testing.assert_array_equal(target, reports[np.arange(64), :, source])
    counts = (pred == target[None, :, None, None]).sum(-1)
    differences = counts[:, :, 5:6] - counts[:, :, CONTROLS]
    a, b = differences.transpose(3, 0, 2, 1)
    correct = np.where(source, b, a)
    wrong = np.where(source, a, b)
    limits = bounds(correct, wrong)
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    delta, ci = _paired(0.75 * correct + 0.25 * wrong, draws)
    selected = np.where(choice[None, :, None, None], pred[..., 1, :], pred[..., 0, :])
    return {
        **limits,
        "actual": np.where(choice, b, a).sum(-1),
        "correctSources": np.asarray((choice == source).sum()),
        "delta": delta,
        "ci": ci,
        "passed": (limits["expected"][..., 48] >= 6) & (ci[..., 0] > 0),
        "strong": limits["worstK"] <= 48,
        **_adaptive(lock, selected, target, raw, draws),
    }


def report():
    choice = valve.read(8895)["choice"]
    raw = [valve.read(n) for n in (8896, 8897)]
    pred = valve.read(8898)["pred"]
    return {
        "run": 8902,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (*range(8894, 8899), 8901)],
        "seed": SEED,
        "layout": (
            "Signed hit differences for filtered internal minus plain internal, direct, "
            "filtered explicit and filtered off. Curves cover 0 to 64 correct sources. "
            "ExpectedK and worstK require at least one extra hit at every k from the "
            "threshold onward, 65 if impossible. Actual uses observed choices. Paired "
            "rate differences use 48/64. Adaptive columns are confidence rule, uniform, "
            "always on, always off. Timing estimates omit switching and classification. "
            "Correct/s uses measured hits divided by replayed elapsed seconds. Drift "
            "compares filtered then plain with diagnostics. Gates use diagnostic hits."
        ),
    }, summarize(data.read(8901), pred, choice, valve.labels(), raw)


if __name__ == "__main__":
    data.io.save(data.file(8902, "score"), *report())
