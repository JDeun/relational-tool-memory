import unittest

import numpy as np
import rtm_repair_casetransfer_data as mod


class NewRequests(unittest.TestCase):
    def setUp(self):
        self.old = mod.io.load(mod.prev.DEST, mod.PINS[7051])
        self.data = mod.panel(self.old)

    def test_roles(self):
        a = self.data
        for name in ("history", "historyIndex", "receipt", "coef", "signal"):
            np.testing.assert_array_equal(a[name], self.old[name])
        self.assertEqual(set(map(tuple, a["index"])), set(np.ndindex(8, 2, 2, 2)))
        self.assertEqual(a["prompt"].shape, (64, 2))
        self.assertFalse(np.isin(a["prompt"], self.old["prompt"]).any())

    def test_unique(self):
        a = self.data
        a["example"][0, 1] = "?"
        with self.assertRaises(ValueError):
            mod.validate(a["example"], a["index"])

    def test_english(self):
        for text, (_, lang, _, _), (x, y) in zip(
            self.data["prompt"][:, 0],
            self.data["index"],
            self.data["example"],
            strict=True,
        ):
            if lang == 0:
                self.assertIn(f"`{x}`", text)
                self.assertIn(f"`{y}`", text)
