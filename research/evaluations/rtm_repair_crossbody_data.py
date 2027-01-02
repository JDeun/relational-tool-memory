"""R6672. Cross instructions and new ticket bodies with balanced fixed histories."""

import numpy as np
import rtm_repair_crossbody_frames as frames
import rtm_repair_orderprobe_data as prev
from rtm_repair_crossbody_novel import NOVEL
from rtm_repair_crossbody_options import HISTORY
from rtm_repair_crossbody_ordinary import GENERAL

REG = "eaa7e3a5365126ebf02e7c2dc3a0f31b7210161c"
io = prev.io
PINS = prev.PINS
SEED = 667201
TAKE = (2, 4, 5, 6)
NAMES = ("qwen", "gemma")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-crossbody-{label}.json"


DEST = file(6672, "data")


def select(ticket, seed):
    """Choose matched history times before reading outcomes."""
    if ticket.shape != (4, 2, 16, 720) or ticket.dtype.kind not in "iu":
        raise ValueError("Expected integer path keys")
    index = np.argsort(ticket, axis=-1, kind="stable").reshape(4, 2, 16, 48, 15)
    if not (
        np.take_along_axis(ticket, index.reshape(ticket.shape), -1)
        == np.repeat(np.arange(48), 15)
    ).all():
        raise ValueError("Unbalanced tickets")
    draw = np.random.default_rng(seed).integers(15, size=index.shape[:-1])
    return np.take_along_axis(index, draw[..., None], -1)[..., 0]


def prepare():
    a = frames.prepare(SEED)
    h = prev.old.held
    b = io.load(h.DEST, PINS[6587])
    # Match semantic slots only here. No key is forwarded to a learned head.
    keys = prev.old.keys
    order = keys(a, frames)[2].ravel()[np.argsort(keys(b, h)[2].ravel())]
    for key in a:
        a[key] = a[key][order]
    np.testing.assert_array_equal(a["family"], b["family"])
    lang = keys(b, h)[1]
    for x, y in zip(keys(a, frames), keys(b, h), strict=True):
        np.testing.assert_array_equal(x, y)
    if set(a["current"].ravel()) & set(b["current"].ravel()):
        raise ValueError("Reused body")
    bank = np.concatenate([np.array(x) for x in (*prev.BLOCKS[1:], NOVEL)], axis=1)
    old = io.load(prev.DEST, PINS[6655])
    if (
        bank.shape != (2, 18, 2)
        or len(set(bank.flat)) != 72
        or len(set(bank.flat) & set(old["question"])) != 56
    ):
        raise ValueError("Duplicate instruction")
    lines = np.array([q for q, c, w in GENERAL])
    lex = np.r_[bank.ravel(), lines]
    if len(set(lex)) != 96:
        raise ValueError("Ambiguous lexicon")
    prompt = np.array(
        [
            [
                [
                    [text.replace(frames.prior_data.EARLY, t) for text in pair]
                    for t, pair in zip(bank[lang, i, r], a["current"], strict=True)
                ]
                for r in range(2)
            ]
            for i in range(18)
        ]
    )
    gen = np.array(
        [
            [f"{q}\nA. {x}\nB. {y}\nAnswer:" for x, y in ((c, w), (w, c))]
            for q, c, w in GENERAL
        ]
    )
    full = np.concatenate([prompt.reshape(-1, 2), gen])
    prefix = []
    for x, y in full:
        p, sep, _ = x.partition("A. ")
        if not sep or not p.endswith("\n") or not y.startswith(p + sep):
            raise ValueError("Nonshared prefix")
        prefix.append(p)
    if len(set(full.ravel())) != 3504 or len(set(prefix)) != 1752:
        raise ValueError("Collision")
    ix = {s: i for i, s in enumerate(lex)}
    row = np.array([ix[s.rstrip().rsplit("\n", 1)[-1]] for s in prefix])
    if not np.array_equal(np.bincount(row), np.r_[np.full(72, 24), np.ones(24)]):
        raise ValueError("Unbalanced question")
    locale = np.r_[np.repeat([0, 1], 36), np.repeat([0, 1], 12)]
    test = []
    for kind in (prev.ASK, HISTORY):
        asks = []
        for sentence, k in zip(lex, locale, strict=True):
            q, c, w = kind[k]
            asks.append(
                [
                    f"{q}\n{sentence}\nA. {x}\nB. {y}\nAnswer:"
                    for x, y in ((c, w), (w, c))
                ]
            )
        test.append(asks)
    return {
        "family": a["family"],
        "language": lang,
        "full": full,
        "prefix": np.array(prefix),
        "defer": a["defer"],
        "question": lex,
        "locale": locale,
        "row": row,
        "ask": np.asarray(test),
    }


def report():
    a = prepare()
    z = io.load(prev.old.held.file(6591, "trust"), PINS[6591])
    take = list(TAKE)
    time = select(z["ticket"][take], SEED + 1)
    c, g, p = np.ogrid[:4, :2, :16, :1][:3]
    parts = io.load(
        io.ROOT / "rtm-autoresearch-6412-prefix-repair-reweight-channel.json",
        PINS[6412],
    )["part"]
    observed = z["observed"][take][c, g, p, time]
    weight = np.stack([w[take][c, g, p, time] for w in z["weight"]])
    history = (parts[observed][None] * weight[..., None]).transpose(0, 4, 1, 2, 3, 5, 6)
    if history.shape != (2, 48, 4, 2, 16, 2, 2) or not np.isfinite(history).all():
        raise ValueError("Invalid evidence")
    return {
        "run": 6672,
        "registration": REG,
        "sources": [PINS[k] for k in (6412, 6587, 6591, 6655)],
        "seed": SEED,
        "sampleSeed": SEED + 1,
        "conditions": TAKE,
        "layout": "18 pairs (6 prior, 8 previously classified, 4 fresh), two roles, 48 new tickets, then 24 general controls. Both displays. Instruction probes in order then history order. One fixed observation per original trajectory and ticket. History by model, ticket, condition, population, path, source, channel.",
    }, {**a, "time": time, "history": history}


if __name__ == "__main__":
    io.save(DEST, *report())
