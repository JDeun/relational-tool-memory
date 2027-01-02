"""Only after sealing and replaying the three primary toggle reports."""

import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_quota import REG, ROOT, enumerate_masks, grid, independent

NEW = io.ROOT / "rtm-dory2-cpu-toggle-10bdce16e"


def paired(scores, yes, layout, english, numeric, signal):
    """Form paired *hit counts*. The assignments never become model inputs."""
    if (
        scores.shape != (16, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or yes.shape != (8, 4, 2)
        or yes.dtype != np.bool_
        or layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
        or any(
            a.shape != (8, 4) or a.dtype != np.bool_ for a in (english, numeric, signal)
        )
        or not np.array_equal(numeric, (layout // 2) % 2 == 0)
    ):
        raise ValueError("Invalid binary switch panel")
    order = np.argsort(layout.ravel())
    lang = english.ravel()[order].reshape(16, 2)
    active = signal.ravel()[order].reshape(16, 2)
    target = yes.reshape(32, 2)[order].reshape(16, 2, 2)
    if (
        (lang[:, 0] == lang[:, 1]).any()
        or (active[:, 0] != active[:, 1]).any()
        or (target[:, 0] != target[:, 1]).any()
        or not (active[:, 0].reshape(8, 2).sum(0) == 6).all()
    ):
        raise ValueError("Expected a common flag and paired translations")
    s = scores
    avg = s[[2, 3]].mean(-1, keepdims=True, dtype=np.float32)
    on = np.concatenate([s[[7, 4, 3, 5]], s[[2, 3]] - avg])
    off = np.concatenate([s[[8, 2, 2, 2]], np.repeat(avg, 2, axis=-1)])
    flag = signal[..., None]
    np.testing.assert_array_equal(np.where(flag, on, off), s[[9, 11, 12, 13, 14, 15]])
    np.testing.assert_array_equal(np.where(flag, off[0], on[0]), s[10])

    good = (np.stack((off, on)) > 0) == yes
    per_pair = good.sum(-1).reshape(2, 6, 32)[:, :, order]
    blocks = per_pair.reshape(2, 6, 16, 2).sum(3).transpose(0, 2, 1)
    row_max = int(good[:, 0].any(0).sum())
    pair_max = int(per_pair[:, 0].max(0).sum())
    hits = ((s > 0) == yes).sum((1, 2, 3)).tolist()
    if not 64 >= row_max >= pair_max >= blocks[:, :, 0].max(0).sum():
        raise ArithmeticError("Inconsistent upper bounds")
    return blocks, active[:, 0], hits, pair_max, row_max


def analyze(scores, yes, layout, english, numeric, signal):
    cells, mask, hits, pair_max, row_max = paired(
        scores, yes, layout, english, numeric, signal
    )
    fixed = max(hits[:6])
    original = max(fixed, *hits[11:])
    seen = hits[9] - original
    output = {}
    cache = {}
    for name, b in (
        ("preserve", original),
        ("recompute", fixed),
        ("alsoBeatBothWriters", max(original, hits[7], hits[8])),
    ):
        if b not in cache:
            tab = enumerate_masks(cells, mask, b)
            if tab != independent(cells, mask, b):
                raise ArithmeticError("Independent mask census mismatch")
            cache[b] = tab
        output[name] = {"floor": b, **cache[b]}
    for key in ("wins", "maxLead", "minLead", "sumLead"):
        for group in ("all", "quota", "exchange"):
            if (
                not output["recompute"][group][key]
                >= output["preserve"][group][key]
                >= output["alsoBeatBothWriters"][group][key]
            ):
                raise ArithmeticError("Strengthening comparator improved RTM")
    return {
        "hits": hits,
        "observedLead": seen,
        "upperHits": {
            "independentRows": row_max,
            "pairs": pair_max,
            "bilingual": output["preserve"]["all"]["maxHits"],
            "quota": output["preserve"]["quota"]["maxHits"],
        },
        "census": output,
    }


def _reports(folder, seal):
    paths = [folder / (k + ".json") for k in ("scores", "check", "detail")]
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError("Wait for primary score, check and detail")
    main, audit, detail = [json.loads(p.read_text()) for p in paths]
    if (
        not main.get("hits")
        or main["hits"] != audit.get("hits")
        or audit.get("seal") != seal
        or audit.get("reproduced") is not True
        or detail.get("seal") != seal
    ):
        raise ValueError("Unverified primary reports")
    return main, detail


def physical(folder, seal, grid_seal):
    if Path(folder).resolve() != NEW.resolve():
        raise ValueError("Wrong panel")
    main, detail = _reports(NEW, seal)
    if grid(ROOT, grid_seal) != json.loads((ROOT / "grid.json").read_text()):
        raise ValueError("Require a verified grid first")
    from rtm_repair_memodaydory_toggle_score import report

    replay = report("detail", NEW, seal)
    if json.loads(json.dumps(replay, allow_nan=False)) != detail:
        raise ValueError("Primary report changed")
    from rtm_repair_memodaydory_mistake_prepare import design, targets
    from rtm_repair_memodaydory_toggle_prepare import TEST

    raw = io.load(NEW / "toggle.json", seal)
    yes, _, english = targets(TEST)
    d = analyze(
        raw["scores"], yes, design(TEST)[1], english, raw["numeric"], raw["signal"]
    )
    if d["hits"] != main["hits"]:
        raise ArithmeticError("Aggregates differ")
    return {"registration": REG, "seal": seal, "gridSeal": grid_seal, **d}
