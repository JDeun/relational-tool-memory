import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_rosepewee as v
import torch


class Invalidation(unittest.TestCase):
    def test_binding(self):
        view = v.View.__new__(v.View)
        view.keep = True
        view.system = (None,)
        s, x, future = torch.zeros(1), torch.ones(2), torch.arange(4)
        view.views = {0: (x.clone(), None, s)}
        view.outputs = {}
        view.c = np.zeros(6, int)
        with patch.object(v.run.model, "resume", return_value=torch.ones(1)) as r:
            for u in (future, future.clone(), -future, future):
                view.follow(0, x, u, s)
            self.assertEqual(r.call_count, 3)
            with self.assertRaises(ValueError):
                view.follow(0, -x, future, s)
            with self.assertRaises(ValueError):
                view.follow(0, x, future, s.clone())
