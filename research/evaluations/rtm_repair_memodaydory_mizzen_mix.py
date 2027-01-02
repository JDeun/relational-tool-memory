"""MIZZEN. Learn the wiring from paired events and write four places.

No held-out labels, instrument readings or action outcomes enter this module.
"""

from fractions import Fraction

import numpy as np
import rtm_repair_memodaydory_bridle as br

BASIS = np.array(
    [[1, -1, -1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, 1, 1, 1]], dtype=np.float64
)
SIGNALS = (0, 1, 4, 5)


def reconstruct(history, include):
    """Include maps a device and opaque mode to whether 11 has been observed."""
    est = []
    for i, (groups, refs) in enumerate(
        zip(history["events"], history["refs"], strict=True)
    ):
        block = []
        for j, (events, ref) in enumerate(zip(groups, refs, strict=True)):
            obs = tuple(
                br.Event(*event) for event in events if include[i, j] or event[0] != 3
            )
            x = br.infer(obs, ref)
            if x is None:
                raise ValueError("Indeterminate wiring")
            coef = (2 * np.asarray(x.table) - 1) @ BASIS / 4
            block.append([*coef, x.sign, int(x.drift > Fraction(1, 4)), float(x.drift)])
        est.append(block)
    return np.array(est, dtype=np.float64)


def calibrate(history):
    before = reconstruct(history, np.zeros((4, 5), dtype=bool))
    after = reconstruct(history, np.ones((4, 5), dtype=bool))
    if before.shape != (4, 5, 7) or not np.array_equal(
        before[:, :, 4:], after[:, :, 4:]
    ):
        raise ValueError("Inconsistent calibration shape or drift")
    changed = np.any(before != after, axis=-1)
    if not np.all(changed.sum(1) == 1):
        raise ValueError("Expected one revision per device")
    return before, after


def combine(views, coeff):
    """For each command pair, combine each of the views with each memory."""
    x, y = views[:, 0, None, :], views[:, 1, None, :]
    a, b, c, d = coeff[:, :, :4].transpose(2, 0, 1)[..., None]
    return a + b * x + c * y + d * x * y


def route(views, coef, kind):
    c = coef.copy()
    if kind == "removed":
        # Same blind mean over the four training functions for all contexts.
        c[:, :, :4] = ((2 * np.asarray(br.KNOWN) - 1) @ BASIS / 4).mean(axis=0)
    elif kind == "swapped":
        c[:, :, [1, 2]] = c[:, :, [2, 1]]
    elif kind != "internal":
        raise ValueError("Invalid write")
    return combine(views[:, :, SIGNALS], c).astype(np.float32)


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def capture(checkpoint, prompts, histories, train):
    import torch
    from rtm_repair_memodaydory_mizzen_read import extract, write

    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if len(prompts) != 1024 or len(histories) != 2:
        raise ValueError("Two independent splits required")
    with torch.no_grad():
        net, cache = extract(checkpoint, prompts, train)
        torch.set_num_threads(4)
        center, direction = [
            torch.as_tensor(cache[k], dtype=torch.float32)
            for k in ("center", "direction")
        ]
        v = cache["views"].astype(np.float64)
        if (
            v.shape != (1024, 2, 6)
            or not np.isfinite(v).all()
            or (np.abs(v) > 1.000001).any()
        ):
            raise ValueError("Invalid slot views")

        def transmit(g):
            h = write(
                net,
                center,
                direction,
                torch.as_tensor(g, dtype=torch.float32).reshape(-1, 4),
            )
            return h.detach().cpu().numpy().reshape(*g.shape[:2], 4, -1)

        def record(g):
            blocks = []
            for j in range(0, len(g), 8):
                h = transmit(g[j : j + 8])
                blocks.append(np.concatenate([h.mean(-2), h[:, :, -1]], axis=-1))
            return np.concatenate(blocks)

        controls = []
        for history in histories:
            ids = np.asarray(history["tools"], dtype=np.int64)
            if ids.shape != (512,) or set(ids) != set(range(4)):
                raise ValueError("Unexpected tool count")
            controls.append([x[ids] for x in calibrate(history)])
        prev, current = [np.concatenate([p[k] for p in controls]) for k in (0, 1)]
        cache.update(previous=prev, current=current)
        cache["internal"] = record(route(v, current, "internal"))
        for kind in ("removed", "swapped"):
            cache[kind] = record(route(v[512:], current[512:], kind))
        cache["prior"] = record(route(v[512:], prev[512:], "internal"))

        # Rebuild the individual event subsets in both directions. The full
        # five requests for each row travel together, including unaffected ones.
        history = histories[1]
        ids = np.asarray(history["tools"][:8])

        def replay(include):
            rows = reconstruct(history, np.full((4, 5), include, dtype=bool))[ids]
            return transmit(route(v[512:520], rows, "internal"))

        old, new, undo, again = (replay(use) for use in (False, True, False, True))
        revised = np.any(prev[512:520] != current[512:520], axis=-1)
        cache.update(
            editOld=old, editNew=new, editUndo=undo, editAgain=again, edited=revised
        )
        checks = {
            "otherStates": same(old[~revised], new[~revised]),
            "changedStates": not same(old[revised], new[revised]),
            "restoredStates": same(old, undo),
            "reappliedStates": same(new, again),
            "nonzeroDirection": bool(torch.linalg.vector_norm(direction) > 0),
        }
        return cache, checks
