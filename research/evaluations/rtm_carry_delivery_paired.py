"""R1960. Contrast the received response with the other branch of its own prefix."""

import numpy as np
import rtm_carry_delivery_center_policy as center
import torch

policy = center.policy
data = policy.data
PATH = data.PATH.with_name("rtm-autoresearch-1960-paired.npz")
NAMES = tuple("paired_" + k for k in policy.KINDS) + ("reversed_internal",)


def siblings():
    # First received bit is least significant. Flip only the newest bit.
    return np.concatenate(
        [2 * k - 2 + (np.arange(2 * k) ^ k) for k in (1, 2, 4, 8, 16, 32, 64)]
    )


def adjust(scores):
    assert scores.shape[-1] == 254 and np.isfinite(scores).all()
    other = scores[..., siblings()]
    delta = 2 * (scores - other) / (abs(scores) + abs(other) + 0.0001)
    np.testing.assert_array_equal(delta[..., siblings()], -delta)
    assert np.max(abs(delta)) <= 2
    return delta


def choose(x, delta):
    impact = x[..., 1, 5]
    b = policy.logits(x, torch.zeros_like(impact)).numpy()
    flags = np.where(delta == 0, impact.numpy() >= 0.01, b + delta >= 0)[
        ..., data.INDEX
    ]
    return np.concatenate([flags, np.ones_like(flags[..., :1, :])], axis=-2).argmax(-2)


def prepare():
    assert data.sha(center.model.PATH) == center.REF
    x = policy.batch()[-1]
    with np.load(center.model.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["names"], policy.KINDS)
        scores = f["scores"]
        assert scores.shape == (6, 384, 254)
        off = choose(x, adjust(np.zeros_like(scores[0])))
        np.testing.assert_array_equal(off, f["off"])
        np.testing.assert_array_equal(
            policy.choose(x[None], torch.from_numpy(scores)).numpy(), f["choice"]
        )
    delta = adjust(scores)
    delta = np.concatenate([delta, -delta[:1]])
    ranks = choose(x, delta)
    for j in range(1, 9):
        state = np.where(ranks < j, ranks, -1)
        assert not np.ptp(state.reshape(7, 384, -1, 2**j), axis=2).any()
    return {
        "source": np.array(center.REF),
        "names": np.array(NAMES),
        "off": off,
        "choice": ranks.astype(np.uint8),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    data.save(PATH, prepare())
