"""R3146. Recompute fold counts independently and perturb excluded labels."""

import json
import unittest

import numpy as np
import rtm_carry_online_current_increment_retain_folds as folds


class Fold(unittest.TestCase):
    def test_exclusion(self):
        rng = np.random.default_rng(314601)
        blocks = []
        for _ in range(5):
            x = rng.random((2, 9, 11, 10))
            z = rng.random((2, 9, 13, 5))
            z[..., 0] = 1
            z[..., -1, 1:] = 0
            effect = rng.random((2, 9, 11))
            residual = rng.random(effect.shape)
            blocks.append([folds.fit.moments(x, z, effect, residual)])
        held = folds.solve(blocks, 2)[0]
        other = folds.solve(blocks, 4)[0]
        blocks[2][0][1][:] *= -1.0
        np.testing.assert_array_equal(held, folds.solve(blocks, 2)[0])
        self.assertGreater(abs(other - folds.solve(blocks, 4)[0]).max(), 0.01)

    def test_reversals(self):
        result = json.loads(
            folds.SOURCE.with_name(
                "rtm-autoresearch-3146-retain-folds.json"
            ).read_text()
        )
        for n, meta in result["folds"].items():
            self.assertEqual(set(meta["trained"]), set(result["trials"]) - {int(n)})
        for name, row in result["decisions"].items():
            i = result["names"].index(name)
            required = []
            for env in ("usual", "shifted"):
                for schedule in ("alarm", "fourth"):
                    tag = f"{env}/{schedule}/all"
                    x = np.array(result["details"][tag]["byTrial"])
                    gain = x[:, i] - x[:, -1]
                    required.append(gain < 0 if env == "usual" else gain > 0)
            ids = np.array(result["trials"])[np.all(required, axis=0)]
            self.assertEqual(ids.tolist(), row["repeats"])
            wins = 0
            for key, detail in result["details"].items():
                v = np.array(detail["byTrial"])
                c = np.array(detail["counts"])
                mean = c @ v / c.sum()
                np.testing.assert_allclose(
                    mean,
                    [result["rows"][key][k] for k in result["names"]],
                    rtol=0,
                    atol=1e-14,
                )
                if key.endswith(("/all", "/matchedReturn")):
                    wins += int(
                        all(
                            mean[i] > mean[result["names"].index(name + suffix)]
                            for suffix in ("-off", "-fast")
                        )
                    )
            self.assertEqual(wins, row["bothWins"])


if __name__ == "__main__":
    unittest.main()
