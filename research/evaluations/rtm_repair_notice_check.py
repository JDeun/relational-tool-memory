"""Independent joint-success reference for one purchased notice inspection."""

import numpy as np


def expected(topic, links, choice):
    """Return success probabilities for every chosen axis, retaining batch axes."""
    topic, links, choice = map(np.asarray, (topic, links, choice))
    if (
        topic.ndim != 1
        or not topic.size
        or topic.dtype.kind not in "iu"
        or links.shape != (4, 2)
        or links.dtype.kind not in "iub"
        or choice.shape[-2:] != (topic.size, 4)
        or choice.dtype.kind not in "iub"
        or not choice.size
        or any(not ((x == 0) | (x == 1)).all() for x in (topic, links, choice))
        or np.unique(links, axis=0).shape[0] != 4
    ):
        raise ValueError(
            "Expected binary topics, four distinct link pairs and one axis per decision"
        )

    # The purchased axis is known after its probe. The other remains unchanged
    # with probability 1/2, increased by 3/8 if the probe covers the risky axis.
    # The two possible risk sources have probabilities 13/20 and 7/20.
    original_axis = np.logical_xor(choice, topic[:, None])
    episode = original_axis == links[:, 0]
    relation = original_axis == links[:, 1]
    return (80 + 39 * episode + 21 * relation) / 160
