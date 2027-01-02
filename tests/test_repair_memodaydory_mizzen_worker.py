"""Hand cases only. No model checkpoint or generated panel."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_bridle as br
import rtm_repair_memodaydory_mizzen_fit as fit
import rtm_repair_memodaydory_mizzen_mix as mix
import rtm_repair_memodaydory_mizzen_worker as worker


class Mizzen(unittest.TestCase):
    def test_table(self):
        logs = [[[i, t[i], 0] for i in range(4)] for t in (*br.KNOWN, br.OR)]
        hist = {"events": [logs], "refs": [[[[0, 0], [1, 1]]] * 5]}
        old = mix.reconstruct(hist, np.zeros((1, 5), bool))
        new = mix.reconstruct(hist, np.ones((1, 5), bool))
        self.assertTrue(np.array_equal(old[0, 4], new[0, 2]))
        self.assertFalse(np.array_equal(old[0, 4], new[0, 4]))
        slots = np.array([[[1.0] * 6, [-1.0] * 6]])
        self.assertEqual(
            mix.route(slots, new, "internal")[0, :, 0].tolist(),
            [1.0, -1.0, 1.0, -1.0, 1.0],
        )
        self.assertEqual(
            mix.route(slots, new, "swapped")[0, :, 0].tolist(),
            [-1.0, 1.0, 1.0, -1.0, 1.0],
        )
        self.assertTrue(np.all(mix.route(slots, new, "removed") == 0))

    def test_hand_readouts(self):
        labels = np.array([list(row) + [-1] for row in zip(*br.KNOWN, strict=True)])
        v = np.array(
            [[[a] * 6, [b] * 6] for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1))] * 2,
            dtype=float,
        )
        table = (2 * np.array((*br.KNOWN, br.OR)) - 1) @ mix.BASIS / 4
        c = np.zeros((8, 5, 7))
        c[:, :, :4] = table
        c[:, 1, 4:6] = 1
        p = c.copy()
        p[:, 4] = c[:, 2]

        def replay(coeff, kind="internal"):
            return mix.route(v, coeff, kind)[..., None]

        prior = replay(p)[4:]
        public = replay(c)
        store = {
            "views": v,
            "current": c,
            "previous": p,
            "internal": fit.reduce_states(public),
            "prior": fit.reduce_states(prior),
            "removed": fit.reduce_states(replay(c, "removed")[4:]),
            "swapped": fit.reduce_states(replay(c, "swapped")[4:]),
            "editOld": prior,
            "editNew": public[4:],
            "editUndo": prior,
            "editAgain": public[4:],
            "edited": np.any(c[4:] != p[4:], axis=2),
        }
        with patch.object(fit, "N", 4):
            result, arr, checks = fit.fit(store, {"observed": labels.tolist()})
        self.assertEqual(result["internal"]["bits"][3], [1, 0, 0, 1, 1])
        self.assertEqual(result["emb"]["ask"][0], [0, 1, 0, 0, 0])
        self.assertTrue(all(checks.values()))
        self.assertEqual(set(checks), worker.READ_FLAGS)
        self.assertEqual(arr["coefficient"].shape, (2,))

    def test_stages(self):
        self.assertNotIn("targets.json", worker.PHASES["fit"][0])
        self.assertNotIn("seed.bin", worker.PHASES["capture"][0])
        self.assertEqual(len(worker.STATE_FLAGS), 5)
