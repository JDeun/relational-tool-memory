"""R7255. Freeze internal votes and three neutral single-pass transport controls."""

import numpy as np
import rtm_repair_gainpair_policy as gain
import rtm_repair_queryshift_data as src
import rtm_repair_valuegrid_policy as old
import torch
from rtm_repair_querybank_layer import QueryMemory
from rtm_repair_queryshift_layer import shift

REG, io, PINS = src.REG, src.io, src.PINS
DEST = src.file(7255, "policy")
ORDER = ("lateRead", "shift", "reverse")
CONTROL = ("neutralLate", "shiftAtLate", "transport")
BASES = (7226, 7227, 7231, 7252, 7253, 7254)


def external(gram, middle, tail, labels, variant, d, axis, off):
    """One neutral pass. No changed downstream query can reach these controls."""
    m, t, y, v, direction = map(torch.as_tensor, (middle, tail, labels, variant, axis))
    m = m.flatten(0, 1)
    t = t.flatten(0, 1)
    v = v.repeat_interleave(2, 0)
    reader = QueryMemory(gram, direction)
    ed = []
    for states, relation in zip(y, d, strict=True):
        signs = states.flatten(0, 1)
        signed = torch.as_tensor(relation).repeat_interleave(2) * torch.tensor(
            [1, -1]
        ).repeat(128)
        late, _ = shift(t, signs, v, signed, direction, 1)
        current, _ = shift(m, signs, v, signed, direction, 1)
        relative = (current.double() - m[:, 4]) / m[:, 4].double().norm(
            dim=-1, keepdim=True
        )
        transferred = (
            t[:, 4] + relative * t[:, 4].double().norm(dim=-1, keepdim=True)
        ).float()
        row = []
        for query in (t[:, 4], late, transferred):
            markers = torch.cat([t[:, :4], query[:, None]], 1)
            e = reader.retrieve(markers, signs, v, signed)[2].reshape(128, 2)
            row.append(((e[:, 0] - e[:, 1]) / 2).numpy())
        ed.append(row)
    return np.concatenate([gain.grid(off, d, z) for z in np.stack(ed, axis=1)], axis=1)


def compare(raw, original, groups):
    x = raw["logits"].astype(float)
    local = x[5 + (groups == 2), np.arange(128)]
    pairs = [(x[0], original["logits"][0]), (x[13], local), (x[14], x[5])]

    def vote(a):
        return gain.base.vote(gain.base.margin(a))

    error = [np.max(abs(a - b)) for a, b in pairs]
    changed = [np.count_nonzero(vote(a) != vote(b)) for a, b in pairs]
    return np.array(
        [
            *error,
            raw["ordinaryError"].max(),
            *changed,
            np.count_nonzero(raw["ordinaryFirst"] != raw["ordinaryLast"]),
        ]
    )


def decide(data, f, raws):
    labels, d = gain.relation(data)
    order = data["order"]
    signs = labels[:, order][:, :, None, :] * np.array([1, -1])[None, None, :, None]
    variant = data["historyIndex"][:, 3][order]
    choices = []
    checks = []
    for j, (raw, original) in enumerate(raws):
        margin = gain.base.margin(raw["logits"])
        more = external(
            data["gram"],
            raw["hidden"],
            raw["tail"],
            signs,
            variant,
            d,
            raw["axis"],
            margin[0],
        )
        internal = gain.base.vote(margin[1:13].reshape(3, 4, 128).transpose(1, 0, 2))
        choices.append(np.concatenate((f["bank"][j], f["grid"][j], internal, more), 1))
        checks.append(compare(raw, original, data["index"][:, 0]))
    bank = np.stack(choices).astype(np.int8)
    audits = np.stack(checks)
    if bank.shape != (2, 4, 395, 128) or not np.isin(bank, [-1, 0, 1]).all():
        raise ValueError("Invalid response bank")
    return {
        "bank": bank,
        "checks": audits,
        "passed": (audits[:, :4] <= 0.002).all(1) & (audits[:, 4:] == 0).all(1),
    }


def inputs():
    data = io.load(src.DEST, PINS[7252])
    f = io.load(old.DEST, PINS[7231])
    raws = (
        (
            io.load(src.file(7253 + j, name), PINS[7253 + j]),
            io.load(src.source.file(7226 + j, name), PINS[7226 + j]),
        )
        for j, name in enumerate(src.MODELS)
    )
    return data, f, raws


def report():
    return {
        "run": 7255,
        "registration": REG,
        "sources": [PINS[n] for n in BASES],
        "newInternal": ORDER,
        "newExternal": CONTROL,
        "gainPairs": gain.PAIRS,
        "layout": "Old 149 columns then three internal interventions then 81 gains per external method. Absolute errors and number changed for neutral, localized change, restoration and ordinary.",
    }, decide(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
