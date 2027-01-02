"""R1747. Allocate exactly k immediate corrections without future information."""

import numpy as np
import rtm_trust_cause_stop_frozen as reader
import torch

early = reader.early
PATH = reader.root / "rtm-autoresearch-1747-choices.npz"
FROZEN = "4e62503cd2980cb90338b9a9238997b03634f029e32dfcddae7aa69fc29ee2f9"


def plan(training):
    # Index by checks left. The next correction bit is known only after waiting.
    future = [np.zeros((256, 4))]
    limits = []
    for t in range(7, -1, -1):
        offers = training[t]
        e = offers[..., 1:2]
        count = 8 - t
        branches = [v.reshape(-1, 2, 4).transpose(1, 0, 2) for v in future]
        cut = [None]
        nxt = [np.zeros((2**t, 4))]
        r = early.RATES[t][:, None]
        for m in range(1, count + 1):
            take = branches[m - 1]
            if m < count:
                price = branches[m] - take
                wait = (1 - e) * price[0] + e * price[1]
                surplus = np.maximum(offers, wait)
                cut.append(price)
            else:
                surplus = offers
            value = (surplus + (1 - e) * take[0] + e * take[1]).mean(1)
            nxt.append((1 - r) * value[0] + r * value[1])
        future = nxt
        limits.append(cut)
    return limits[::-1]


def actions(offers, limits):
    n = offers[0].shape[1]
    result = np.zeros((9, 4, n, 256), dtype=np.uint8)
    for k in range(1, 9):
        left = np.full((n, 256, 4), k, dtype=int)
        for i, (v, cuts) in enumerate(zip(offers, limits, strict=True)):
            assert left.min() >= 0 and left.max() <= 8 - i
            yes = left == 8 - i
            for m, price in enumerate(cuts[1:], start=1):
                e = v[..., 1:2]
                take = v >= ((1 - e) * price[0] + e * price[1])
                event = take[early.BITS[:, i], :, early.PREFIX[:, i]].transpose(1, 0, 2)
                yes |= (left == m) & event
            left -= yes
            result[k] |= yes.transpose(2, 0, 1).astype(np.uint8) << i
        assert not left.any()
    for t in range(8):
        node = (result & ((1 << (t + 1)) - 1)).reshape(9, 4, n, 2 ** (t + 1), -1)
        assert (node == node[..., :1]).all()
    return result


def build():
    assert reader.sha(reader.PATH) == FROZEN
    _, data = reader.inputs()
    training = early.opportunities(early.read(True))
    limits = plan(training)
    for i, t in enumerate(early.thresholds(training)[:-1]):
        np.testing.assert_allclose(limits[i][1], t, rtol=0, atol=1e-14)
    chosen = actions(early.opportunities(data), limits)
    with np.load(reader.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(chosen[1], (1 << f["chosen"][:4].astype(int)))
    return {
        "source": np.array(FROZEN),
        "names": np.array(early.NAMES),
        "mask": chosen,
        "prices": np.concatenate([v for cut in limits for v in cut[1:]], axis=1),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    early.seal.hist.noise.pairs.base.save(build(), PATH)
