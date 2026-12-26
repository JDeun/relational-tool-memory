"""R8583. Recount timed requests against the four archived R8574 decisions."""

import numpy as np
import rtm_repair_memodaylatency_data as data
import rtm_repair_memodayrank_data as rank
from rtm_repair_memodayprofile_front import Front
from rtm_repair_memodayprofile_verify import SETTINGS, _integers, _stack, _times
from rtm_repair_memodayscope_data import cue

SEED = 858201


def inputs(panel, public, days):
    """Check both rule prompts and the reconstructed dates before scoring."""
    with Front(panel, panel) as front:
        p = np.arange(256)
        a, b, pairs = front.fetch(p, p % 32)
        np.testing.assert_array_equal([cue(t) for t in a], public["marked"])
        np.testing.assert_array_equal([cue(t) for t in b], public["other"])
        np.testing.assert_array_equal(pairs, days[p % 32])
    for key in SETTINGS:
        n = 128 if key.endswith("1") else 32
        blocks = _integers(panel[key], (n, 4), 4).reshape(-1, 4, 4)
        if not (
            (np.sort(blocks, axis=2) == np.arange(4)).all()
            and (np.sort(blocks, axis=1) == np.arange(4)[:, None]).all()
        ):
            raise ValueError("Every four batches must balance each reader's position")


def verify(raw, reference, target, marked):
    reference = _integers(reference, (4, 256, 32), 8)
    target = _integers(target, (256, 32), 8)
    first = np.unique(marked, return_index=True)[1]
    if np.shape(marked) != (256,) or first.size != 128:
        raise ValueError("Expected 128 distinct normalized notices")
    panel = np.random.default_rng(857701)
    for b, n, indices in ((1, 128, first), (8, 32, np.arange(256))):
        p = _integers(raw[f"p{b}"], (n, b), 256).astype(np.int64)
        o = _integers(raw[f"o{b}"], (n, b), 32).astype(np.int64)
        expected = 32 * panel.permutation(indices) + panel.permutation(
            np.arange(n * b) % 32
        )
        actual = (32 * p + o).ravel()
        if b == 8:
            # The tokenizer may reorder requests for batching, preserving pairs.
            expected, actual = np.sort(expected), np.sort(actual)
        np.testing.assert_array_equal(actual, expected)
    rng = np.random.default_rng(SEED)
    records = []
    for key in SETTINGS:
        size = int(key[-1])
        p, o = raw[f"p{size}"], raw[f"o{size}"]
        n = len(p)
        days = _integers(raw[key + "Pred"], (n, 4, size), 8).transpose(1, 0, 2)
        calls = _integers(raw[key + "Calls"], (), 2**31)
        cached = key.startswith("cached")
        if int(calls) != (0 if cached else 2 * (n + 4) * 4 * size):
            raise AssertionError(f"Wrong SQL count for {key}")
        cache = _integers(raw[key + "CacheBytes"], (), 2**62)
        if (int(cache) > 0) != cached:
            raise AssertionError(f"Unexpected feature cache for {key}")
        matches = (days == reference[:, p, o]).sum(axis=(1, 2))
        rate = (days == target[p, o]).mean(axis=(1, 2))
        result = _times(raw[key], size, rng)
        result.update(
            calls=calls,
            matches=matches,
            valid=matches * 1000 >= 999 * n * size,
            correctPerSecond=rate * result["rps"],
            cacheBytes=cache,
        )
        records.append(result)
    out = _stack(records)
    hits = (reference == target).sum(axis=(1, 2))
    out.update(
        hits=hits,
        accuracy=hits / 8192,
        cacheMatches=np.stack(
            [
                (raw[f"full{b}Pred"] == raw[f"cached{b}Pred"]).sum(axis=(0, 2))
                for b in (1, 8)
            ]
        ),
        readerBytes=_integers(raw["weightBytes"], (4,), 2**48).astype(np.int64)
        + _integers(raw["centerBytes"], (4,), 2**48),
        eligible=out["valid"][:, [1, 2, 3, 2]] & out["valid"][:, [0, 0, 0, 3]],
    )
    lo, hi = out["interval"].transpose(2, 0, 1)
    out["clear"] = out["eligible"] & (np.abs(out["change"]) > 5) & ((lo > 0) | (hi < 0))
    return out


def report():
    public = rank.read(8570)
    inputs(data.read(8577), public, rank.read(8571)["test"])
    ref = _integers(rank.read(8574)["prediction"], (2, 3, 22, 256, 32), 8)
    target = rank.read(8575)["target"]
    out = _stack(
        [
            verify(
                data.read(8579 + j),
                ref[j, 0, [10, 0, 14, 20]],
                target,
                public["marked"],
            )
            for j in range(2)
        ]
    )
    weights = data.read(8578)
    for j, name in enumerate(data.MODELS):

        def size(key, name=name):
            return weights[name + "_" + key].nbytes

        np.testing.assert_array_equal(
            out["readerBytes"][j],
            [
                size("linear") + size("center"),
                size("rank") + size("internal"),
                size("rank"),
                weights[name + "_rank"][0].nbytes + size("orientation"),
            ],
        )
    score = data.read(8582)
    for key, expected in score.items():
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                out[key], expected, rtol=1e-12, atol=1e-10, err_msg=key
            )
        else:
            np.testing.assert_array_equal(out[key], expected, strict=True, err_msg=key)
    return {
        "run": 8583,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (8570, 8571, 8574, 8575, 8577, 8578, 8579, 8580, 8582)
        ],
        "models": data.MODELS,
        "arms": data.ARMS,
        "settings": SETTINGS,
        "bootstrap": SEED,
        "layout": (
            "Model, setting, reader. Compare rank with write, rank with copy and "
            "sign with copy to linearF, then rank with copy to sign with copy. "
            "SQL includes four warmup batches. Cache matches use full vs cached "
            "outputs per batch size. Hits use all first-seed rows. Measured "
            "matches and correct/s use only the 128 or 256 timed requests."
        ),
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8583, "verify"), *report())
