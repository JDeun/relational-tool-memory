"""Freeze the second set of 12 tools. Reuse the same 16 development implementations."""

import numpy as np
import rtm_context_gate as gate
import rtm_context_novel as novel

data = gate.source.plan.data
io = gate.io
DEST = gate.source.plan.file(5848, "observations")
TEXT = gate.source.plan.file(5848, "text")


def report():
    old = io.load(data.DEST, gate.source.trial.OLD)
    if len(novel.NAMES) != 12 or set(novel.NAMES) & set(data.NAMES):
        raise ValueError("Overlapping names")
    rows = []
    for key in novel.NAMES:
        for marker in novel.MARKERS:
            for strict in (True, False):
                record = novel.run(key, marker, reverse=False, strict=strict)
                if (
                    record[0] != 2 - int(strict)
                    or not record[-1]
                    or marker in record[-1]
                ):
                    raise ValueError("Unexpected observation")
                rows.append((key, marker, strict, *record))
    logs = np.array(rows, str).reshape(12, 2, 2, 7)
    msg = logs[:, 0, :, -1]
    np.testing.assert_array_equal(msg, logs[:, 1, :, -1])
    descriptions = np.array([novel.NOTES[key] for key in novel.NAMES])
    if (
        descriptions.shape != (12, 2, 2)
        or any(t.endswith(".") for t in descriptions.flat)
        or len(set(msg.flat) | set(old["messages"].flat)) != 80
        or len(set(descriptions.flat) | set(old["notes"].flat)) != 160
    ):
        raise ValueError("Repeated text or unexpected style")
    messages = np.concatenate((old["messages"][:16], msg))
    notes = np.concatenate((old["notes"][:16], descriptions))
    batch = data.pack(messages, notes)
    original = io.load(data.TEXT, gate.source.plan.SOURCE)
    for k in ("ids", "devNotes"):
        np.testing.assert_array_equal(batch[k], original[k])
    for k, index, cut in (("records", 0, 96), ("prompts", 1, 128)):
        mask = data.orders()[index] >= cut
        np.testing.assert_array_equal(batch[k] != original[k], mask)
    meta = {"registration": gate.REG, "run": 5848}
    return (
        {
            **meta,
            "prior": gate.source.trial.OLD,
            "held": novel.NAMES,
            "axes": "rows includes only 12 new tools. messages and notes include 16 development tools first.",
        },
        {"rows": logs, "messages": messages, "notes": notes},
        meta,
        batch,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    a, b, c, d = report()
    io.save(DEST, a, b)
    io.save(TEXT, c, d)
