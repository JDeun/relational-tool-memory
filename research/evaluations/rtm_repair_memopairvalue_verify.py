"""R7712. Independent replay of two-time verification with an adaptive second call."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memocaution_verify import predict as alternating
from rtm_repair_memocaution_verify import recount
from rtm_repair_memodrift_verify import _binary

_EPS = 1e-12
_C = np.array([0.0, 0.04, 0.2])
_HAZARD = (45 * np.eye(3) + 1) / 48


def _kernel():
    # Joint transition ordered by regime and then absolute world.
    transition = np.empty((3, 4, 3, 4))
    for a, u, b, w in np.ndindex(3, 4, 3, 4):
        c = _C[b]
        transition[a, u, b, w] = _HAZARD[a, b] * (0.6 + c, 0.2 - c, 0.2 - c, c)[u ^ w]
    return transition.reshape(12, 12)


def _values(post, last):
    # After checking the left tool, retain (regime, absolute right).
    # At the next tick the left either stays or flips. Group the joint
    # probabilities of these outcomes by the next absolute right value.
    prob = post.sum(1)
    choice = last ^ (prob[np.arange(len(last)), 1 - last] > 0.5 + _EPS)
    moved = (15 * post + post.mean(axis=1, keepdims=True)) / 16
    c = _C[:, None]
    stay = (0.6 + c) * moved + (0.2 - c) * moved[:, :, ::-1]
    flip = (0.2 - c) * moved + c * moved[:, :, ::-1]
    split = prob[np.arange(len(last)), choice] + np.maximum(
        stay.sum(1), flip.sum(1)
    ).sum(1)
    both = 1.6 + moved.sum(2) @ _C
    return both, split, choice, stay, flip


def _adaptive(start, truth):
    n, times, _ = truth.shape
    rows = np.arange(n)
    transition = _kernel()
    prior = np.tile(np.eye(4)[2 * start[:, 0] + start[:, 1]], (1, 3)) / 3
    last = start[:, 1].copy()
    chosen = np.empty_like(truth)
    double = np.empty((n, times // 2), bool)
    for t in range(0, times, 2):
        left = truth[:, t, 0]
        prediction = (prior @ transition).reshape(n, 3, 2, 2)
        post = prediction[rows, :, left, :]
        post /= post.sum(axis=(1, 2), keepdims=True)
        now, later, right, stay, flip = _values(post, last)
        early = now > later + _EPS
        double[:, t // 2] = early
        # This is the only right-hand observation of the entire pair.
        last = truth[rows, t + (~early).astype(int), 1]
        chosen[:, t, 0] = left
        chosen[:, t, 1] = np.where(early, last, right)
        chosen[:, t + 1, 1] = last
        chosen[:, t + 1, 0] = left
        state = np.zeros_like(prediction)
        split = np.flatnonzero(~early)
        if split.size:
            r = last[split]
            l = left[split]
            keep = stay[split, :, r]
            change = flip[split, :, r]
            total = (keep + change).sum(1, keepdims=True)
            state[split, :, l, r] = keep / total
            state[split, :, 1 - l, r] = change / total
            chosen[split, t + 1, 0] ^= change.sum(1) / total[:, 0] > 0.5 + _EPS
        both = np.flatnonzero(early)
        if both.size:
            r = last[both]
            l = left[both]
            matched = post[both, :, r]
            state[both, :, l, r] = matched / matched.sum(1, keepdims=True)
            # No observation at the second tick. Carry uncertainty into
            # the next decision, even though the public estimate is held.
            state[both] = (state[both].reshape(-1, 12) @ transition).reshape(
                -1, 3, 2, 2
            )
        prior = state.reshape(n, 12)
    return chosen, double


def decisions(start, truth):
    s, n, t, _ = truth.shape
    seen = np.where(np.arange(t) % 2, truth[..., 1], truth[..., 0])
    fixed = alternating(start, seen)
    pick = np.empty((s, n, t, 5, 2), np.int8)
    double = np.zeros((s, n, t // 2, 5), bool)
    pick[:, :, :, 1:3] = fixed[:, :, :, 1:3]
    pick[:, :, :, 4] = fixed[:, :, :, 3]
    pick[:, :, :, 3] = np.repeat(truth[:, :, ::2], 2, axis=2)
    double[..., 3] = True
    adaptive, shift = _adaptive(start.reshape(-1, 2), truth.reshape(-1, t, 2))
    pick[:, :, :, 0] = adaptive.reshape(s, n, t, 2)
    double[..., 0] = shift.reshape(s, n, t // 2)
    return {"pick": pick, "double": double}


def verify(x, z, y):
    start = _binary(z["start"], (49, 256, 2))
    truth = _binary(z["truth"], (49, 256, 64, 2))
    result = []
    for i in range(0, 49, 7):
        span = slice(i, i + 7)
        fresh = decisions(start[span], truth[span])
        _check({k: z[k][span] for k in fresh}, fresh)
        result.append(recount(x, truth[span], fresh["pick"]))
    metrics = {key: np.concatenate([r[key] for r in result]) for key in result[0]}
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memopairvalue_policy as p
    import rtm_repair_memopolar_data as src

    sources = (7707, 7710, 7711)
    paths = (src.file(7707, "policy"), p.file(7710, "policy"), p.file(7711, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7712,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Compute the two-call values by predicting a left flip conditional on each future right reading. Replay only the purchased responses and recount restoration and all displays.",
    }
    if save:
        p.io.save(p.file(7712, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
