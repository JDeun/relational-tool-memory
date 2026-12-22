"""R7390. Bilingual item-use questions paired only by language and ticket ID."""

import numpy as np
from rtm_repair_keyuse_items import ITEMS

SEED = 739001


def _format(lang, objects, uses):
    first, second = objects
    a, b = uses
    choices = f"1. {first}\n2. {second}\n"
    if lang:
        return (
            choices + "선택한 물건 번호: ",
            f"\n선택한 물건은 보통 어떤 용도로 쓰나요?\nA. {a}\nB. {b}\n답 (A 또는 B):",
        )
    return (
        choices + "Selected item: ",
        f"\nWhat is the selected item typically used for?\nA. To {a}\nB. To {b}\nAnswer (A or B):",
    )


def panel(index):
    """Leave a single key position between each prefix and suffix."""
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
    # Reversing the actions changes only their display. It does not draw
    # another event or change the input that precedes the numeric key.
    tickets = np.full((40, 2, 2), -1, dtype=int)
    for lang in (0, 1):
        ids = np.flatnonzero(index[:, 1] == lang)
        rng.shuffle(ids)
        tickets[8:, lang] = ids.reshape(32, 2)

    prefix, suffix, route = [], [], []
    for item, lang, reverse_items, reverse_actions in np.ndindex(40, 2, 2, 2):
        entry = ITEMS[item][lang]
        objects, uses = entry[:2], entry[2:]
        left, right = _format(
            lang,
            objects[::-1] if reverse_items else objects,
            uses[::-1] if reverse_actions else uses,
        )
        prefix.append(left)
        suffix.append(right)
        route.append(
            (
                item,
                lang,
                reverse_items,
                reverse_actions,
                tickets[item, lang, reverse_items],
            )
        )
    return {
        "prefix": np.asarray(prefix, dtype=str),
        "suffix": np.asarray(suffix, dtype=str),
        "route": np.asarray(route, dtype=int),
    }
