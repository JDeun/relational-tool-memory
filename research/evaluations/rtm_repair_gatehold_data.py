"""R6735. Split by instruction before rendering the two display orders."""

import numpy as np
import rtm_repair_crossbody_data as old
import rtm_repair_gatehold_dev as dev
from rtm_repair_crossbody_options import HISTORY
from rtm_repair_gatehold_en import EN
from rtm_repair_gatehold_ko import KO

REG = "a8121180886e4d1eff854a41a5b25113e1340eb3"
PINS, io = old.PINS, old.io
SEED = 673501


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-gatehold-{label}.json"


DEST = file(6735, "data")


def prepare(z):
    train = np.concatenate(
        [z["question"][:72].reshape(2, 18, 2)[:, 14:], np.asarray((dev.EN, dev.KO))], 1
    )
    held = np.asarray((EN, KO))
    general = z["question"][72:]
    if train.shape != (2, 12, 2) or held.shape != (2, 8, 2) or general.shape != (24,):
        raise ValueError("Bad splits")
    return render(z, train, held, SEED)


def render(z, train, held, seed):
    general = z["question"][72:]
    total = train.size
    if (
        train.shape != (2, total // 4, 2)
        or held.shape != (2, 8, 2)
        or general.shape != (24,)
    ):
        raise ValueError("Unexpected training or evaluation splits")
    lex = np.concatenate([train.ravel(), held.ravel(), general])
    lang = np.r_[np.repeat([0, 1], total // 2), np.repeat([0, 1], 16), z["locale"][72:]]
    if len({t.casefold() for t in lex}) != total + 56 or set(held.flat) & set(
        z["question"]
    ):
        raise ValueError("Instruction overlap")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(lex))
    inverse = np.argsort(perm)
    ask = []
    for t in perm:
        s = lex[t]
        if any(c in s for c in ("\n", "A. ", "B. ")):
            raise ValueError("Question boundary")
        question, x, y = HISTORY[lang[t]]
        ask.append(
            [f"{question}\n{s}\nA. {a}\nB. {b}\nAnswer:" for a, b in [(x, y), (y, x)]]
        )
    row = []
    display = []
    original = z["full"][14 * 96 : 14 * 96 + 48]
    for j, r, f in np.ndindex(8, 2, 48):
        i = z["language"][f]
        before = z["question"][36 * i + 28]
        prompt = held[i, j, r]
        if not all(s.count(before) == 1 for s in original[f]):
            raise ValueError("Unexpected body")
        display.append([s.replace(before, prompt) for s in original[f]])
        row.append(inverse[total + 16 * i + 2 * j + r])
    prefix = []
    for x, y in display:
        stem, sep, _ = x.partition("\nA. ")
        if not sep or not y.startswith(stem + sep):
            raise ValueError("Mismatched order")
        prefix.append(stem + "\n")
    if len(set(np.asarray(display).flat)) != 1536 or len(set(prefix)) != 768:
        raise ValueError("Unexpected duplicates")
    return {
        "question": lex[perm],
        "locale": lang[perm],
        "trainIndex": inverse[:total],
        "trainY": np.tile([1, -1], total // 2),
        "heldIndex": inverse[total : total + 32].reshape(2, 8, 2),
        "ordinaryIndex": inverse[total + 32 :],
        "ask": np.asarray(ask),
        "full": np.asarray(display),
        "prefix": np.asarray(prefix),
        "row": np.asarray(row),
        "family": z["family"],
        "language": z["language"],
    }


def report():
    z = io.load(old.DEST, PINS[6672])
    return {
        "run": 6735,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[6672]],
        "layout": "48 labeled training instructions, 32 separately written instructions and 24 prior generic controls. Randomized instruction-only capture order. Cross 8 held pairs with 48 bodies and both placements, conditioning only on language. Reuse prior anchors, defer and ordinary classifier outputs.",
    }, prepare(z)


if __name__ == "__main__":
    io.save(DEST, *report())
