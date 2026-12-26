"""Reindex previously captured contexts for the within-tool exemplar study."""

import json

import numpy as np
import rtm_context_novel_plan as novel

plan = novel.plan
io = novel.io
SEED = 593101
FIELDS = ("mlpInput", "gate", "residual", "logits")


def routing():
    """Map output slots to original within-tool slots. Keep outside model input."""
    rng = np.random.default_rng(SEED)
    notes = np.empty((40, 4), dtype=np.int64)
    messages = np.empty((40, 2), dtype=np.int64)
    for t in range(40):
        notes[t] = rng.permutation(4)
        messages[t] = rng.permutation(2)
    return notes, messages


def _sources(i):
    if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i not in (0, 1):
        raise ValueError("Expected 0 for Qwen or 1 for Gemma")
    name = plan.MODELS[i]
    return (
        (plan.data.TEXT, plan.SOURCE),
        (plan.file(5839 + i, "read-" + name), plan.READ[i]),
        (novel.data.TEXT, novel.TEXT),
        (plan.file(5849 + i, "novel-" + name), novel.LOCKS[i]),
    )


def metadata(i):
    """Return answer readout settings for both releases after checking manifest pins."""
    sources = _sources(i)
    for path, digest in sources:
        if io.sha(path) != digest:
            raise ValueError("Unexpected context manifest")
    old, new = (json.loads(path.read_text()) for path, _ in sources[1::2])
    if (
        old["name"] != plan.MODELS[i]
        or new["name"] != old["name"]
        or old["revision"] != new["revision"]
        or old["source"] != plan.SOURCE
        or new["source"] != plan.READ[i]
        or new["text"] != novel.TEXT
        or old["ordinary"] != [6, 0]
        or new["ordinary"] != [6, 0]
        or new["restored"] != 0
        or new["replayError"] > 0.001
        or max(new["liveError"]) > 0.001
        or any(
            old["question"][key] != new["readout"]["question"][key]
            for key in ("tokenIds", "softcap")
        )
    ):
        raise ValueError("Incompatible frozen context captures")
    return {
        "name": old["name"],
        "revision": old["revision"],
        "question": old["question"],
        "sources": {path.name: digest for path, digest in sources},
    }


def _assemble(first, read, second, replacement):
    enc, order = plan.data.orders()
    for k in ("ids", "devNotes"):
        np.testing.assert_array_equal(first[k], second[k])
    for k, index, perm, cutoff in (
        ("records", "records", enc, 96),
        ("prompts", "rows", order, 128),
    ):
        np.testing.assert_array_equal(first[k] != second[k], perm >= cutoff)
        np.testing.assert_array_equal(
            replacement[index], np.flatnonzero(perm >= cutoff)
        )

    def join(a, b, perm, subset):
        # b is in the archived replacement order, not original tool order.
        if len(a) != len(perm) or len(b) != len(subset) or a.shape[1:] != b.shape[1:]:
            raise ValueError("Mismatched archive axes")
        return np.concatenate((a[np.argsort(perm)], b[np.argsort(perm[subset])]))

    records, rows = replacement["records"], replacement["rows"]
    raw = join(first["records"], second["records"][records], enc, records)
    texts = np.array([s.removeprefix("Text: ").removesuffix("\nMeaning:") for s in raw])
    if len(set(texts)) != 240 or any(
        not s.strip() or plan.data.isolate(s) != text
        for s, text in zip(texts, raw, strict=True)
    ):
        raise ValueError("Unrecognized or duplicated context record")
    states = join(
        read["record_mlpInput"], replacement["repl_record_mlpInput"], enc, records
    )
    ni, mi = routing()
    tool = np.arange(40)[:, None]
    note = 6 * tool + 2 + ni
    error = 6 * tool + mi
    display = 8 * tool[:, :, None] + 2 * ni[:, :, None] + mi[:, None, :]
    prompts = join(first["prompts"], second["prompts"][rows], order, rows)
    out = {
        "notes": texts[note],
        "messages": texts[error],
        "noteH": states[note],
        "errorH": states[error],
        "prompts": prompts[display],
    }
    for k in FIELDS:
        out[k] = join(read[k], replacement["repl_" + k], order, rows)[display]
    for t, q, d in np.ndindex(display.shape):
        expected = plan.data.question(
            out["notes"][t, q], out["messages"][t, d], out["messages"][t, 1 - d]
        )
        if out["prompts"][t, q, d] != expected:
            raise ValueError("Prompt does not match shuffled note and error records")
    if (
        out["logits"].shape != (40, 4, 2, 2)
        or out["mlpInput"].shape != out["residual"].shape
        or out["mlpInput"].shape != (40, 4, 2, states.shape[-1])
        or out["gate"].ndim != 4
        or not all(np.isfinite(out[k]).all() for k in (*FIELDS, "noteH", "errorH"))
    ):
        raise ValueError("Invalid frozen tensor or missing answer logits")
    return out


def build(i):
    """Return 16 development tools and 24 previously evaluated tools, without IDs."""
    metadata(i)
    return _assemble(*(io.load(path, lock) for path, lock in _sources(i)))
