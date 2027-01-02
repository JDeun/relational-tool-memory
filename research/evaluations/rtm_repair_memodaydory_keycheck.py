"""Replay cache intervention transcripts outside SQLite in parallel across histories."""

import numpy as np


def check_history(bank):
    n = len(bank["old"])
    count = (bank["episodes"][..., 0] != bank["episodes"][..., 1]).sum(1)
    prefer = np.where(
        count[:, 1] == count[:, 0], bank["tie"], count[:, 1] > count[:, 0]
    )
    perm = bank["permutation"]
    np.testing.assert_array_equal(count, bank["count"])
    np.testing.assert_array_equal(np.sort(perm), np.arange(n))
    if (perm == np.arange(n)).any():
        raise ValueError("Placebo read its own history")
    initial = bank["initial"]
    np.testing.assert_array_equal(initial[:, 0], -1)
    np.testing.assert_array_equal(initial[:, 2], prefer)
    np.testing.assert_array_equal(initial[:, 3], prefer[perm])
    np.testing.assert_array_equal(initial[:, 4:], initial[:, 1:3])
    np.testing.assert_array_equal(bank["effective"][:, 0] + bank["effective"][:, 2], 1)
    np.testing.assert_array_equal(bank["effective"][:, 3], -1)


def replay(bank, plan, raw):
    check_history(bank)
    n = len(bank["old"])
    shape = (n, 4, 3, 2, 4, 6)
    for k, last in (("site", 8), ("replica", 8), ("reply", 8), ("pred", 32), ("ns", 2)):
        if raw[k].shape != (*shape, last) or raw[k].dtype != (
            np.int64 if k == "ns" else np.int8
        ):
            raise ValueError("Invalid measured arrays")
        if k != "ns":
            a = raw[k]
            np.testing.assert_array_equal(a[:, :, :, :, :2], a[:, :, :, :, 2:])
            if k != "replica":
                for x in (a[:, 3], a[:, :, 0]):
                    np.testing.assert_array_equal(
                        x, np.broadcast_to(x[..., :1, :], x.shape)
                    )
    if (
        (raw["ns"] <= 0).any()
        or (raw["pages"] <= 0).any()
        or raw["pages"].shape != (2,)
    ):
        raise ValueError("Invalid resource capture")
    np.testing.assert_array_equal(
        np.sort(raw["schedule"], axis=-1), np.broadcast_to(np.arange(6), shape)
    )
    np.testing.assert_array_equal(bank["cache"][:, 0, 0, 0], bank["cache"][:, 0, 1, 0])
    nrow = n * 6
    i = np.repeat(np.arange(n), 6)
    mode = np.tile([0, 0, 0, 0, 1, 2], n)
    starts = bank["initial"].ravel()
    rank = bank["order"].argsort(axis=1)[i]
    old = bank["old"][i]
    rows = np.arange(nrow)
    for link, copy, twin, phase in np.ndindex(4, 3, 2, 2):
        idx = (slice(None), link, copy, twin, phase)
        site, replica, reply = (
            raw[k][idx].reshape(nrow, 8) for k in ("site", "replica", "reply")
        )
        state = np.zeros((nrow, 32), np.int8)
        node = np.ones(nrow, int)
        for step in range(8):
            a = plan["action"][node]
            options = np.where(state == a[:, None], rank, 32)
            if (options.min(1) == 32).any():
                raise ValueError("No eligible site")
            chosen = options.argmin(1)
            relative = plan["key"][mode, node]
            selected = (starts + relative) % 2
            copy_id = np.where(a == 0, 0, np.where(starts < 0, 1, 2 + selected))
            np.testing.assert_array_equal(chosen, site[:, step])
            np.testing.assert_array_equal(copy_id, replica[:, step])
            if phase == 0:
                expected = bank["truth"][i, twin, chosen]
            else:
                second = bank["cache"][i, copy, twin, 1, chosen]
                valid = (copy_id >= 2) & (copy_id - 2 == bank["effective"][i, link])
                fresh = bank["cache"][i, 0, twin, 1, chosen]
                expected = np.where(
                    copy_id == 0,
                    bank["cache"][i, 0, twin, 0, chosen],
                    np.where(valid & bank["refresh"][i, chosen], fresh, second),
                )
            np.testing.assert_array_equal(reply[:, step], expected)
            bit = (expected != old[rows, chosen]).astype(int)
            next_state = np.array([[1, 2], [3, 4], [4, 5]], np.int8)
            state[rows, chosen] = next_state[a, bit]
            node = 2 * node + bit
        change = plan["flip"][node[:, None] - 256, state]
        np.testing.assert_array_equal(
            raw["pred"][idx].reshape(nrow, 32), np.where(change, -old, old)
        )
    return {
        "decisions": int(np.prod(shape)),
        "reads": int(np.prod(shape) * 8),
        "restored": True,
        "placebo": True,
        "reproduced": True,
    }
