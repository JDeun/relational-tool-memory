"""Lock scores, probabilities and purchases before any held operation is queried."""

import json

import numpy as np
import rtm_context_data as data
import rtm_context_predict as pred

io = data.io
ADD = "e4502f95045eacd0144638a05e17c5f771ba7541"
SOURCE = "2f73b9ea50d1631328fc79441018a7904d9c5ea1052d0836ffc43eea5d4603ab"
READ = (
    "775c14157d684255107c0b33bda47a01f3a12bbcf2a9d78dbbf83afee76e456d",
    "be2fcbb159e85fcc5404b4932c6ddb1eb26e7346f1f4ea54d58a8dd9186695dc",
)
BIND = (
    "b071d229f81f530378d5c30e4651b76270ad65a4804054afd9af8211cff20050",
    "46ba560e8cd3f12b116dbd71ea05d1f06fdacc81a8acfca331579f65fcfcba9a",
)
MODELS = ("qwen", "gemma")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-context-{label}.json"


def load(i, plain, lock):
    name = MODELS[i]
    text = io.load(data.TEXT, SOURCE)
    base = file(5839 + i, "read-" + name)
    read = io.load(base, READ[i])
    path = file((5844 if plain else 5841) + i, ("plain-" if plain else "bind-") + name)
    write = io.load(path, lock)
    meta = json.loads(path.read_text())
    if (
        meta["source"] != READ[i]
        or meta["name"] != name
        or meta["registration"] != (ADD if plain else data.REG)
        or meta["restored"] != 0
        or meta["ordinary"] != [6, 0]
        or max(meta["liveError"]) > 0.001
        or meta["replayError"] > 0.001
    ):
        raise ValueError("Failed replay")
    if plain:
        text, rows, records = pred.binding.strip(text)
        for name, sel in (("rows", rows), ("records", records)):
            np.testing.assert_array_equal(write[name], sel)
        for k, sel in (
            ("mlpInput", rows),
            ("logits", rows),
            ("record_mlpInput", records),
        ):
            read[k][sel] = write["repl_" + k]
    return text, read, write


def audit(text, read, write, perm, reference):
    # Randomize the record address space, shuffle displayed rows and
    # independently change the order of the held questions as a leak check.
    rng = np.random.default_rng(584300)
    ids = rng.permutation(168)
    rows = rng.permutation(224)
    new = {
        "ids": ids[text["ids"][rows]],
        "devNotes": ids[text["devNotes"]],
        "records": text["records"][np.argsort(ids)],
    }
    enc = {
        "record_mlpInput": read["record_mlpInput"][np.argsort(ids)],
        "mlpInput": read["mlpInput"][rows],
        "logits": read["logits"][rows],
    }
    tape = {k: write[k][rows] for k in ("e", "r")}
    for k in ("h", "logits"):
        tape[k] = write[k][:, rows]
    ix = np.r_[np.arange(64), 64 + rng.permutation(48)]
    inverse = np.argsort(ix)
    perm = perm[rows]
    altered = inverse[perm // 2] * 2 + perm % 2
    recovered = pred.infer(new, enc, tape, altered)[:, inverse]
    np.testing.assert_allclose(reference, recovered, atol=1e-10, rtol=0)
    return float(abs(reference - recovered).max())


def compute(i, plain, lock):
    text, read, write = load(i, plain, lock)
    return from_arrays(text, read, write)


def from_arrays(text, read, write):
    perm = data.orders()[1]

    def infer(bad=False):
        return pred.infer(text, read, write, perm, damaged=bad)

    scores = infer()
    gap = audit(text, read, write, perm, scores)
    clean = pred.prepare(scores)
    damaged = infer(True)
    np.testing.assert_array_equal(damaged[:, :64], scores[:, :64])
    bad = pred.prepare(damaged, clean["scale"])
    restored = infer()
    fixed = pred.prepare(restored)
    np.testing.assert_array_equal(scores, restored)
    for k in clean:
        np.testing.assert_array_equal(clean[k], fixed[k])
    for name in ("noWrite", "baseLogits", "neutral", "old"):
        j = pred.ARMS.index(name)
        np.testing.assert_array_equal(damaged[j], scores[j])
    return {
        **clean,
        "score": scores,
        "badScore": damaged,
        "badProb": bad["prob"],
        "badPay": bad["pay"],
        "fixedProb": fixed["prob"],
        "fixedPay": fixed["pay"],
        "renumberError": gap,
    }


def run(plain, locks, original=None):
    n = 5846 if plain else 5843
    rows = [compute(i, plain, digest) for i, digest in enumerate(locks)]
    values = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if plain:
        first = io.load(file(5843, "plan"), original)
        for k in ("scale", "cv"):
            np.testing.assert_array_equal(values[k], first[k])
    io.save(
        file(n, "plan"),
        {
            "run": n,
            "registration": data.REG,
            "extension": ADD,
            "models": MODELS,
            "arms": pred.ARMS,
            "plain": plain,
            "sources": locks,
            "read": READ,
            "axes": "model,arm,question; score has development LOO first then 48 transfer pairs with both displays; bad swaps only held memory links; fixed restores them",
        },
        values,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run(False, BIND)
