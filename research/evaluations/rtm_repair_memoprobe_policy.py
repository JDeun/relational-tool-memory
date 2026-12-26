"""R7614. Commit a blind choice of past input and the complete response table."""

import numpy as np
import rtm_repair_memoprobe_data as src
from rtm_repair_memorepeat_policy import history
from rtm_repair_memoselect_policy import choose, gap

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7614, "policy")


def rerun():
    return np.asarray(
        [
            history(functions, past, probe)
            for _, functions, past, probe, _ in src.factories()
        ]
    )


def selection(phi):
    if phi.shape[:3] != (32, 3, 2) or not np.isfinite(phi).all():
        raise ValueError("Expected frozen panel")
    bank = (
        phi.reshape(8, 4, 3, 2, -1)[:, :, :2]
        .transpose(0, 2, 1, 3, 4)
        .reshape(8, 2, 8, -1)
        .repeat(4, 0)
    )
    scores = np.einsum("ijad,ikd->ijak", bank, phi[:, 2])
    quality = scores.max(-1)
    pick = 1 + choose(quality[:, 1, None, :] - quality[:, 0, :, None])
    return pick, scores[..., 0] - scores[..., 1]


def read(r, d):
    x = r["logits"]
    if (
        x.shape != (8, 8, 5, 5, 1024, 2)
        or r["off"].shape != (1024, 2)
        or r["alpha"].shape != (8, 8, 5, 1024)
        or not all(np.isfinite(v).all() for v in r.values())
    ):
        raise ValueError("Invalid trace")
    if (
        r["alpha"].min() < 0
        or r["alpha"].max() > 1
        or r["liveNorm"].shape != (6, 64)
        or r["liveNorm"][0].any()
        or not r["liveNorm"][1:].any(1).all()
    ):
        raise ValueError("Invalid weight or norm")
    if (
        r["ordinaryError"].shape != (24,)
        or r["ordinaryError"].any()
        or not np.array_equal(r["ordinaryFirst"], r["ordinaryLast"])
        or r["restoreError"].shape != (8, 5, 5)
        or r["restoreError"].any()
    ):
        raise ValueError("Changed ordinary or restored outputs")
    idx = d["liveRows"]
    slot = 2 * (idx // 32 % 4) + d["liveWorld"]
    ref = np.stack([r["off"][idx], *[x[slot, slot, 0, k, idx] for k in range(5)]])
    live = abs(ref - r["liveLogits"])
    np.testing.assert_array_equal(live, r["liveError"])
    stats = np.array(
        [live.max(), r["replayError"].max(), abs(r["off"] - r["native"]).max()]
    )
    if stats.max() > 0.003:
        raise ValueError("Excessive replay error")
    # Confirm the two angle tests use identical base and single-record paths.
    np.testing.assert_array_equal(
        x[:, :, 0][:, :, [0, 3, 4]], x[:, :, 1][:, :, [0, 3, 4]]
    )
    y = gap(x.reshape(8, 8, 5, 5, 32, 2, 4, 2, 2, 2))
    base = gap(r["off"].reshape(32, 2, 4, 2, 2, 2))

    def function_only(v):
        w = v.transpose(4, 5, 6, 7, 0, 1, 2, 3)
        return choose(w[:, :, [0, 3]].reshape(32, 8, 8, 8, 5, 5))

    full = function_only(y)[..., 0, :]
    y[:, :, :4] -= base
    return function_only(y), full, stats


def same_outputs(table, actions, full, pick):
    bank = table[:, :, 1:].reshape(8, 4, 2, 2).transpose(0, 2, 1, 3).reshape(8, 2, 8)
    for g, pos in np.ndindex(8, 2):
        i = slice(4 * g, 4 * g + 4)
        for a, b in zip(
            *np.where(np.triu(bank[g, pos, :, None] == bank[g, pos, None, :], 1)),
            strict=True,
        ):
            for v, axis in (
                (actions[:, i], 3 + pos),
                (full[:, i], 3 + pos),
                (pick[i], 1 + pos),
            ):
                if not np.array_equal(v.take(a, axis), v.take(b, axis)):
                    raise ValueError("Response depends on hidden donor identity")
    return bank


def policy(d, raw):
    pick, margin = selection(d["testPhi"].astype(float))
    repeated = rerun()
    if not np.array_equal(repeated, d["runs"][:, :2]):
        raise ValueError("Changed repeat table")
    actions, full, stats = map(np.stack, zip(*(read(r, d) for r in raw), strict=True))
    bank = same_outputs(repeated, actions, full, pick)
    return {
        "actions": actions,
        "full": full,
        "stats": stats,
        "pick": pick,
        "margin": margin,
        "bank": bank,
        "repeat": repeated,
    }


def report():
    d = io.load(src.DEST, PINS[7611])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7612)]
    return {
        "run": 7614,
        "registration": REG,
        "sources": [PINS[n] for n in (7611, 7612, 7613)],
        "layout": "Twice the chance of checking the first input. Paired change votes by backbone, pair, context, slots, reader and action. Full votes for the primary reader. Actual repeats exclude all queries.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
