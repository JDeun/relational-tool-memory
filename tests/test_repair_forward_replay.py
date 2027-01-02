"""R7369. Synthetic matrices with exactly two surviving programs in each slot."""

import unittest

import numpy as np
from rtm_repair_forward_replay import replay
from rtm_repair_ruleprobe_verify_programs import _programs

_ANCHORS = ("11 16 27|35 58 71|77 89 96", "12 25 29|37 51 68|80 92 99")
_HISTORY = ("86 15 65|80 98 72|11 47 37", "32 35 44|28 99 27|49 77 96")
_QUERY = "50 56 57|68 94 73|64 28 25"
_PROBE = "79 34 41|88 28 71|53 92 17"
# Fixed grammar indices, in order of latent world.
_IDS = ((3, 15), (8, 26), (30, 18), (44, 50), (61, 73), (70, 88), (95, 83), (104, 110))


def _fixture():
    values = {x: _programs(x) for x in (*_ANCHORS, *_HISTORY, _QUERY, _PROBE)}
    routes = np.array(list(np.ndindex(8, 2, 8)))
    np.random.default_rng(7369).shuffle(routes)
    random = np.random.default_rng(736904).integers(4, size=16)
    chosen = np.column_stack((np.zeros(16, int), random, np.ones(16, int)))
    probes = np.tile([_ANCHORS[0], _PROBE, _ANCHORS[1], _QUERY], (16, 1))
    anchor, history, observed, first = [], [], [], []
    for s in range(16):
        ids = _IDS[s // 2]
        anchor.append([(x, values[x][ids[0]]) for x in _ANCHORS])
        history.extend((x, values[x][i]) for i in ids for x in _HISTORY)
        first.append([4 * s + 2 * (s % 2), 4 * s + 1 + 2 * ((s // 2) % 2)])
        observed.append([[values[probes[s, k]][i] for i in ids] for k in chosen[s]])
    ticket, truth = [], []
    mass = np.zeros((7, 128, 4, 2), int)
    for t, (g, language, j) in enumerate(routes):
        s = 2 * g + language
        flip = j % 2
        outcomes = [values[_QUERY][i] for i in _IDS[g]]
        ticket.append([_QUERY, outcomes[flip], outcomes[1 - flip]])
        truth.append([1 - 2 * flip, 2 * flip - 1])
        # Anchor probes match both rules. Non-monotone probes identify the
        # correct world, favoring its rule four to one.
        for world in (0, 1):
            bucket = 2 * (s % 2 == world) + ((s // 2) % 2 == world)
            side = world ^ flip
            fav = 4 if world == 0 else 1
            alt = 5 - fav
            select = random[s] in (1, 3)
            mass[:, t, bucket, side] = [
                1,
                4,
                fav if select else 4,
                fav,
                4,
                alt if select else 4,
                alt,
            ]
    return {
        "index": routes[:, :2],
        "anchor": np.array(anchor),
        "historyExample": np.array(history),
        "reindex": np.array(first),
        "ticket": np.array(ticket),
        "truth": np.array(truth).T,
        "chosen": chosen,
        "probes": probes,
        "observed": np.array(observed),
        "collision": np.tile([4, 2, 4, 2], (16, 1)),
        "mass": mass,
    }


class ForwardReplay(unittest.TestCase):
    def test_two_worlds_all_buckets_and_shuffled_queries(self):
        d = _fixture()
        self.assertIsNone(replay(d))
        d["index"] = np.column_stack((d["index"], np.arange(128)))
        self.assertIsNone(replay(d))

    def test_swap_historical_display_changes_only_bucket(self):
        d = _fixture()
        d["reindex"] ^= 2
        d["mass"] = d["mass"][:, :, ::-1]
        self.assertIsNone(replay(d))

    def test_rejects_inconsistent_measurements(self):
        d = _fixture()
        for name in ("anchor", "observed", "historyExample", "ticket"):
            damaged = d[name].copy()
            damaged[0].flat[-1] = "000 000 000"
            with self.assertRaises(ValueError):
                replay({**d, name: damaged})
        for name in ("collision", "chosen", "reindex", "mass", "truth"):
            damaged = d[name].copy()
            damaged.flat[0] += 1
            with self.assertRaises(ValueError):
                replay({**d, name: damaged})

    def test_channel_order_and_invalid_layout(self):
        d = _fixture()
        d["mass"][[3, 6]] = d["mass"][[6, 3]]
        with self.assertRaises(ValueError):
            replay(d)
        with self.assertRaises(ValueError):
            replay({**d, "index": d["index"][:, :1]})
