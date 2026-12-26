"""R5887. Freeze the fifth set of new tools and the pre-fitted readout for each display."""

import json

import numpy as np
import rtm_prefix_center as center
import rtm_retrieval_native as native

prior = center.plan.data
io = prior.io
REG = "f950fa2d065ed801b65e44961cb8646c6f925b22"
BEFORE = "cf15326c60a6dd219264d0ed40c031c579ed1935cbd2a510daae67d8ffbc10c8"
FITS = "ecaf6d6af41eb44cbb73937d56fd475678127faa964dcaf8350781ae3973a8f6"
DEST = prior.file(5887, "observations")
TEXT = prior.file(5887, "text")


def weights(fits, headers):
    perm = prior.old.orders()[1]
    # Two orientations of each of four requests per tool. Every novel
    # display receives the exact same fit, regardless of the true meaning.
    fold = np.minimum(perm // 8, 16)
    result = {}
    for i, name in enumerate(center.plan.MODELS):
        result[name + "Header"] = np.array(headers[i], dtype=np.int64)
        result[name + "Theta"] = fits["coef"][i, fold]
        np.testing.assert_array_equal(
            result[name + "Theta"][perm >= 128],
            np.broadcast_to(fits["coef"][i, -1], (96, 3)),
        )
    return result


def report():
    orig, second, third = prior._history()
    fourth = io.load(prior.DEST, BEFORE)
    all_old = (
        prior.old.NAMES
        + prior.prior.prior.novel.NAMES
        + prior.prior.native.NAMES
        + prior.native.NAMES
    )
    if len(native.NAMES) != 12 or len(set(all_old + native.NAMES)) != 76:
        raise ValueError("Expected distinct modules")
    rows = []
    for name in native.NAMES:
        for marker in native.MARKERS:
            for strict in (True, False):
                record = native.run(name, marker, reverse=False, strict=strict)
                stage, klass, raw, clean = record
                if (
                    stage != 2 - int(strict)
                    or not klass
                    or not raw
                    or not clean.strip()
                    or marker in clean
                    or native.redact(name, raw) != clean
                ):
                    raise ValueError("Unexpected diagnostic")
                rows.append((name, marker, strict, *record))
    logs = np.array(rows, str).reshape(12, 2, 2, 7)
    msg = logs[:, 0, :, -1]
    np.testing.assert_array_equal(msg, logs[:, 1, :, -1])
    desc = np.array([native.NOTES[name] for name in native.NAMES])
    if desc.shape != (12, 2, 2) or any(
        not s.strip() or s.endswith(".") for s in desc.flat
    ):
        raise ValueError("Invalid pair of paraphrases")
    for key, new, total in (("messages", msg, 152), ("notes", desc, 304)):
        groups = (orig[key], second[key][16:], third[key][16:], fourth[key][16:], new)
        if (
            len({s.rstrip(".").casefold() for rows in groups for s in rows.flat})
            != total
        ):
            raise ValueError("Repeated earlier diagnostic or prompt")
    messages = np.concatenate((orig["messages"][:16], msg))
    notes = np.concatenate((orig["notes"][:16], desc))
    v = prior.pack(messages, notes)
    fit = io.load(center.DEST, FITS)
    headers = json.loads(center.DEST.read_text())["headers"]
    for i in range(2):
        _, coef = center.ridge(fit["features"][i], center.plan.pred.Y)
        np.testing.assert_allclose(coef, fit["coef"][i], atol=1e-10, rtol=0)
    params = weights(fit, headers)
    meta = {"run": 5887, "registration": REG, "fit": FITS}
    return (
        {**meta, "held": native.NAMES, "prior": BEFORE},
        {"messages": messages, "notes": notes, "rows": logs},
        meta,
        {**v, **params},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    a, b, c, d = report()
    io.save(DEST, a, b)
    io.save(TEXT, c, d)
