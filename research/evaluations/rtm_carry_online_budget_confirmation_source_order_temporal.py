"""R5720. Native, temporally ordered confirmations for predicting co-change."""

import argparse

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_quota as previous

check, source = previous.check, previous.source
paired = previous.frozen
partial = paired.provider
base = partial.base
REG = "d6abff95200d8aaf8d8ef9b88d860961f2ad6801"
LOCK = "a839996032fe80e382a1857db529c52e752f514e6520552ffcbaa71f54b7e9af"
DEST = check.ROOT / "rtm-autoresearch-5720-confirmation-source-order_temporal.json"
RAW = DEST.with_suffix(".npz")
SEED = 572000
CH = partial.CH
N = 4096
CATALOG = np.array(list(np.ndindex(*([2] * 6))), dtype=np.int8).reshape(64, 2, 3)
KEYS = ("run", "registration", "source", "simulation", "characters", "rate", "groups")


def draw(rng, rates, *, training):
    rate = np.asarray(rates)
    if rate.ndim != 1 or not np.all((rate >= 0) & (rate <= 1)):
        raise ValueError("A switching probability per history")
    n = len(rate)
    state = np.empty((n, 4), np.int8)
    state[:, 0] = rng.integers(2, size=n)
    transition = rng.random((n, 3)) < rate[:, None]
    state[:, 1:] = state[:, :1] ^ np.logical_xor.accumulate(transition, axis=1)
    steps = 4 if training else 11
    active = state[:, np.minimum(np.arange(steps), 3)]
    shape = (n, steps)
    neighbors, shifted = partial._orders()
    x = rng.integers(24, size=shape)
    b = neighbors[x, rng.integers(4, size=shape)]
    s = rng.integers(2, size=shape)
    t = rng.integers(2, size=shape)
    mode = np.full(shape, 2)
    if not training:
        mode[:, 3:] = rng.integers(3, size=(n, 8))
    fs = rng.integers(2, size=shape)
    ft = np.where(active, fs, rng.integers(2, size=shape))
    return np.stack((x, b, shifted[x], s, t, mode, fs, ft), -1).astype(np.int8), state


class Server:
    def __init__(self, worlds, ch, *, outcomes=False):
        self._w = worlds.reshape(-1, 8)
        self._training = worlds.shape[1] == 4
        self._seen = set()
        self._outcomes = outcomes
        self._ch = ch

    def request(self, i, action):
        i = base.provider._index(i, len(self._w))
        only = not self._training and action == "targets" and i % 11 >= 3
        if self._outcomes != only:
            raise PermissionError("Wrong phase")
        if (i, action) in self._seen:
            raise ValueError("Already read")
        self._seen.add((i, action))
        return self._w[i]

    def history(self, i):
        w = self.request(i, "history")[:6]
        old = tuple(base._combined(w, j, self._ch[0]) for j in range(5))
        return (*old, base._combined(w, 0, self._ch[0], now=True))

    def probe(self, i, peer, pair):
        peer = base.provider._index(peer, 2)
        pair = base.provider._index(pair, 6)
        w = self.request(i, "probe")
        return base.probe(partial.rewire._current(w, peer + 1), self._ch[1], pair)[1]

    def targets(self, i):
        w = self.request(i, "targets")
        text = "|".join(base.parts(self._ch[2]))
        return tuple(base.apply(partial.rewire._current(w, j), text) for j in (3, 4))


def summarize(records):
    if (
        records.ndim != 2
        or records.shape[1] != 4
        or not np.isin(records, [0, 1, 2, 3]).all()
    ):
        raise ValueError("Four actual joint confirmations required")
    past = records[:, :3]
    features = np.stack((past // 2, past % 2), axis=1)
    target = np.isin(records[:, 3], [0, 3])
    index = features.reshape(-1, 6) @ np.array([32, 16, 8, 4, 2, 1])
    np.testing.assert_array_equal(CATALOG[index], features)
    return (
        index,
        target,
        np.bincount(index, minlength=64),
        np.bincount(index[target], minlength=64),
    )


def report(collect=False):
    source.prev.verify(previous.DEST, LOCK)
    rng = np.random.Generator(np.random.PCG64(SEED))
    w, state = draw(rng, np.full(N, 0.125), training=True)
    if collect:
        if RAW.exists() or DEST.exists():
            raise FileExistsError("Replay archived training cases")
        server = Server(w, CH)
        obs = np.asarray([server.history(i) for i in range(4 * N)]).reshape(N, 4, 6)
    else:
        with np.load(RAW) as f:
            obs, replies, strings = [
                f[k] for k in ("observations", "replies", "strings")
            ]
    c = paired.decode(obs, CH[0])
    act = paired.prepare(c)
    active, peer, pair, _ = act
    if not active.all():
        raise ValueError("Anchor must change")
    if collect:
        replies = np.array(
            [
                server.probe(i, int(p), int(k))
                for i, (p, k) in enumerate(zip(peer.flat, pair.flat, strict=True))
            ]
        ).reshape(N, 4)
        strings = np.asarray([server.targets(i) for i in range(4 * N)]).reshape(N, 4, 2)
    yes = paired.responses(c, act, replies)
    y = paired.decode(strings, CH[2])
    records = paired.completed(c, y, yes)
    index, labels, counts, hits = summarize(records)
    np.testing.assert_array_equal(records, 2 * w[..., 6] + w[..., 7])
    np.testing.assert_array_equal(index.shape, (N,))
    if counts.min() <= 0:
        raise ValueError("Incomplete pattern coverage")
    doc = {
        "run": 5720,
        "registration": REG,
        "source": LOCK,
        "simulation": SEED,
        "rate": 0.125,
        "characters": CH,
        "groups": N,
        "historyOutputs": obs.size,
        "interventions": replies.size,
        "targets": strings.size,
        "patterns": len(counts),
        "countRange": [int(counts.min()), int(counts.max())],
        "positive": int(hits.sum()),
        "axes": {
            "worlds": "group time x y z s t mode flipS flipT, audit only",
            "states": "hidden coupling states for validation only",
            "observations": "group time 5 old + current anchor outputs",
            "replies": "group time historical diagnostic",
            "strings": "group time two current target outputs",
            "records": "group time observed pair encoded 2*S+T",
            "index": "group input pattern",
            "labels": "group agreement on fourth confirmation",
            "catalog": "pattern sentinel/target time",
            "counts/hits": "per pattern training statistics",
        },
    }
    return doc, {
        "worlds": w,
        "states": state,
        "observations": obs,
        "replies": replies,
        "strings": strings,
        "records": records,
        "index": index,
        "labels": labels,
        "catalog": CATALOG,
        "counts": counts,
        "hits": hits,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    source.store_results(*report(parser.parse_args().collect), DEST, KEYS)
