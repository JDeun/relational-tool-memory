"""R8638. Independently reconstruct first arrivals, exchanged scores and native edits."""

import numpy as np
from rtm_repair_memodayanchor_names import normalize
from rtm_repair_memodaycontext_recount import _recover
from rtm_repair_memodaymirror_text import bank, places
from rtm_repair_memodayscope_data import cue
from rtm_repair_memodayscope_math import _compare, _get


def _arrivals(raw, public):
    """Map each displayed row to its earliest matching row in this lifetime."""
    ids = {s: i for i, s in enumerate(bank())}
    texts = public["prompts"]
    if len(ids) != 256 or len(texts) != 256 or set(texts) != set(ids):
        raise ValueError("Expected a permutation of all 256 public notices")
    indices = [ids[s] for s in texts]
    names = np.asarray(places())[indices]
    np.testing.assert_array_equal(names, public["places"])
    views = [
        tuple(map(cue, normalize(t, p))) for t, p in zip(texts, names, strict=True)
    ]
    np.testing.assert_array_equal(public["marked"], [a for a, _ in views])
    np.testing.assert_array_equal(public["other"], [b for _, b in views])

    source = np.empty((256, 4), dtype=np.int64)
    reverse = np.zeros(256, dtype=bool)
    for i, (a, b) in enumerate(views):
        if i % 64 == 0:
            unordered, ordered = {}, {}
        if a == b:
            raise ValueError("Ambiguous role reversal")
        first = unordered.setdefault(frozenset((a, b)), i)
        reverse[i] = views[first][0] != a
        source[i] = first, ordered.setdefault((a, b), i), first, i
    expected = (source == np.arange(256)[:, None]).reshape(32, 8, 4).swapaxes(1, 2)
    np.testing.assert_array_equal(
        raw["miss"], np.broadcast_to(expected, (3, 32, 4, 8)), strict=True
    )
    counts = expected.reshape(4, 8, 4, 8).sum(axis=(1, 3))
    np.testing.assert_array_equal(counts, np.tile([16, 32, 16, 64], (4, 1)))

    # The cache stores floating scores. In particular a swapped zero stays a tie.
    sign = np.where(reverse, -1, 1)
    timed = _get(raw, "timedMargin", (3, 32, 4, 8)).transpose(0, 2, 1, 3)
    timed = timed.reshape(3, 4, 256)
    for arm in range(3):
        replay = timed[:, arm, source[:, arm]]
        if arm != 1:
            replay = replay * sign
        np.testing.assert_array_equal(timed[:, arm], replay)
    hot = _get(raw, "hotMargin", (3, 3, 256))
    replay = hot[:, 0, source[:, 0]] * sign
    np.testing.assert_array_equal(hot, np.broadcast_to(replay[:, None], hot.shape))
    return reverse.reshape(4, 64).sum(axis=1)


def _rms(x):
    return np.sqrt(np.maximum(np.mean(x * x, axis=-1, keepdims=True), 1e-12))


def audit(raw, ep, public, name):
    """Use float64 for reconstructed edits and native precision for signed ties."""
    reversed_hits = _arrivals(raw, public)
    pairs = _recover(ep, "test")
    width = ep[name + "_finalMean"].size
    center = _get(ep, name + "_finalMean", (width,))
    if not width or center.any():
        raise ValueError("The direct reversal requires a zero center")
    h, b, f, g = (
        _get(raw, key, (256, width)) for key in ("h", "otherH", "final", "otherFinal")
    )
    rank = _get(ep, name + "_learned", (3, 2, 2, width))[:, 0]
    direct = _get(ep, name + "_linearF_v", (3, width))

    def dot(x, weights):
        return weights @ (x / _rms(x)).T / np.sqrt(width)

    gate = np.tanh(dot(h - b, rank[:, 0]))
    edit = gate[..., None] * rank[:, None, 1]
    delta = np.stack((edit * _rms(h), -edit * _rms(b)), axis=1)
    delta_error = np.abs(_get(raw, "delta", delta.shape) - delta).max()
    linear = dot(f - g, direct)
    recorded = _get(raw, "linear", linear.shape)
    linear_error = np.abs(recorded - linear).max()
    flips = np.count_nonzero((recorded >= 0) != (linear >= 0))

    logits = _get(raw, "logits", (3, 2, 256, 8))
    gaps = raw["logits"][..., 0] - raw["logits"][..., 1]
    margin = gaps[:, 0] - gaps[:, 1]
    np.testing.assert_array_equal(raw["margin"], margin)
    ix = np.arange(120)
    p, o = ix * 256 // 120, ix % 32
    selected = pairs[o, (margin[:, p] < 0).astype(int)]
    values = _get(raw, "values", (3, 256, 8, 8))
    chosen = values[np.arange(3)[:, None], p, selected]
    reference = np.concatenate((logits[:, :, p], chosen[:, None]), axis=1)
    live_error, live_changes = _compare(reference, _get(raw, "live", reference.shape))

    # Cache hits may have been encoded in different batches. All eight
    # hypothetical date writes are diagnostic, outside the live-sample gate.
    hot = _get(raw, "hotValues", values.shape)
    return {
        "reversedHits": reversed_hits,
        "deltaError": np.asarray(delta_error),
        "linearError": np.asarray(linear_error),
        "linearFlips": np.asarray(flips),
        "liveError": live_error,
        "liveChanges": live_changes,
        "hotValueError": np.asarray(np.abs(hot - values).max()),
        "hotValueChanges": np.asarray(
            np.count_nonzero(hot.argmax(-1) != values.argmax(-1))
        ),
        "mechanism": np.asarray(
            max(delta_error, linear_error, live_error.max()) < 0.003
            and not flips
            and not live_changes.any()
        ),
    }
