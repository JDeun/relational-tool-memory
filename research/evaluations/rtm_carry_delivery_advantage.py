"""R1939. Aggregate future deliveries before assigning the sign of the training advantage."""

import numpy as np
import rtm_carry_delivery_stopping_policy as prior
import torch

data = prior.data
PATH = data.PATH.with_name("rtm-autoresearch-1939-advantage.npz")


def advantages(gain, prob, hit):
    n, k, d = gain.shape
    assert hit.shape == (n, k - 1, d) and prob.shape == (n, d) and d == 2**k
    after = gain[:, -1]
    parts = []
    for j in reversed(range(k - 1)):
        gap = gain[:, j] - after
        parts.append((gap * prob).reshape(n, -1, 2 ** (j + 1)).sum(1))
        after = torch.where(hit[:, j], gain[:, j], after)
    return torch.cat(parts[::-1], dim=1), after


def prepare():
    x, gain, prob, _ = prior.batch()
    zero = torch.zeros_like(x[..., 1, 5])
    score = prior.logits(x, zero)
    hit = x[:, prior.INDEX, 1, 5] >= 0.01
    assert torch.equal(hit, score[:, prior.INDEX] >= 0)
    a, ref = advantages(gain, prob, hit)
    forced = prior.choose(x, zero)
    torch.testing.assert_close(
        gain.gather(1, forced[:, None])[:, 0], ref, rtol=0, atol=0
    )
    # Also compute by forcing a fresh start immediately after each decision.
    check = []
    for j in range(7):
        later = torch.cat((hit[:, j + 1 :], torch.ones_like(hit[:, :1])), dim=1)
        rank = later.long().argmax(1) + j + 1
        delta = (gain[:, j] - gain.gather(1, rank[:, None])[:, 0]) * prob
        k = 2 ** (j + 1)
        check.append(torch.stack([delta[:, r::k].sum(1) for r in range(k)], 1))
    torch.testing.assert_close(a, torch.cat(check, 1), rtol=0, atol=1e-12)
    return {
        "source": np.array(prior.LOCK),
        "advantage": a.numpy(),
        "eligible": (score.abs() < 2).numpy(),
        "baseline": (ref * prob).sum(1).numpy(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    data.save(PATH, doc)
    selected = doc["advantage"][doc["eligible"]]
    print(
        len(selected),
        int((selected > 0).sum()),
        int((selected < 0).sum()),
        doc["baseline"].sum(),
    )
