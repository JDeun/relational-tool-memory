"""R7399. Pair displayed object names with bilingual use questions."""

import numpy as np
from rtm_repair_keycopy_items import ITEMS
from rtm_repair_keyuse_panel import _format

SEED = 739901


def panel(index):
    """Use only ticket language for assignment, with no key or answer field."""
    index = np.asarray(index)
    if (
        index.shape != (128, 2)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1], (0, 1)).all()
        or np.count_nonzero(index[:, 1]) != 64
    ):
        raise ValueError("Expected 128 operation and language pairs, 64 per language")
    if np.shape(ITEMS) != (40, 2, 4):
        raise ValueError("Expected 40 bilingual item pairs")

    rng = np.random.default_rng(SEED)
    tickets = np.full((40, 2, 2), -1, dtype=int)
    for lang in (0, 1):
        ids = np.flatnonzero(index[:, 1] == lang)
        rng.shuffle(ids)
        tickets[8:, lang] = ids.reshape(32, 2)

    objects, suffix, route = [], [], []
    for item, lang, reverse_items, reverse_actions in np.ndindex(40, 2, 2, 2):
        words = ITEMS[item][lang]
        names = words[:2]
        actions = words[2:]
        if reverse_items:
            names = names[::-1]
        if reverse_actions:
            actions = actions[::-1]
        # Retain the exact strings for span assignment. Reversing the
        # actions alone does not change the names or the selected ticket.
        objects.append(names)
        suffix.append(_format(lang, names, actions)[1])
        route.append(
            (
                item,
                lang,
                reverse_items,
                reverse_actions,
                tickets[item, lang, reverse_items],
            )
        )
    route = np.asarray(route, dtype=int)
    return {
        "objects": np.asarray(objects, dtype=str),
        "suffix": np.asarray(suffix, dtype=str),
        "route": route,
        "language": route[:, 1].copy(),
    }
