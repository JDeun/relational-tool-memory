"""Check translation alignment, slim captures and ticket pairing."""

import unittest

import numpy as np
import rtm_repair_langpair_verify as audit
from test_repair_glass_verify import routes
from test_repair_roletrust_verify import capture, trained


def texts():
    # Synthetic target and distractor orders, independent of the panel seed.
    version, lang, target = np.unravel_index(np.arange(64), (4, 2, 8))
    side = (version + target) % 2
    pair = np.where(
        side[:, None] == np.arange(2), target[:, None], (target[:, None] + 3) % 8
    )
    selectors = []
    for j in range(4):
        source = audit.prior
        header = source.tools.DESCRIPTIONS if j < 2 else audit.DESC_KO
        requests = (
            (source.EN, source.KO)
            if j % 2 == 0
            else (audit.EN_FROM_KO, audit.KO_FROM_EN)
        )
        rows = []
        for t, p in enumerate(pair):
            ko = lang[t] ^ (j % 2)
            query = requests[ko][target[t]][version[t]]
            tail = (
                f"요청: {query}\n어떤 작업을 요청했나요?\n답:"
                if ko
                else f"Request: {query}\nWhich operation is requested?\nAnswer:"
            )
            rows.append(
                [f"A. {header[a]}\nB. {header[b]}\n{tail}" for a, b in (p, p[::-1])]
            )
        selectors.append(rows)
    route = np.array(selectors)
    prompt = np.array(
        [s.replace("\n", ". State: pending\n", 2) for s in route.ravel()]
    ).reshape(route.shape)
    original = {"route": route[0], "prompt": prompt[0], "pair": pair, "coef": np.eye(2)}
    data = {**original, "route": route[1:], "prompt": prompt[1:]}
    return original, data, (side, lang, version)


class LangPairVerify(unittest.TestCase):
    def test_text_and_versions(self):
        original, data, labels = texts()
        result, *actual = audit.panels(original, data)
        self.assertEqual(len(result), 4)
        np.testing.assert_array_equal(actual, labels)
        with self.assertRaises(ValueError):
            audit.panels(original, {**data, "coef": -data["coef"]})
        # Switch only translated requests between two versions of one target.
        for key in ("route", "prompt"):
            data[key][0, [0, 32]] = data[key][0, [32, 0]]
        with self.assertRaisesRegex(ValueError, "paired translation"):
            audit.panels(original, data)

    def test_slim_decoding(self):
        raw = capture(7023)
        coef = trained(raw, np.arange(64) % 2)
        slim = {
            k: v
            for k, v in raw.items()
            if not k.startswith(("split", "signal", "status"))
        }
        grid = np.array([-0.9, 0.0, 0.9])
        full = audit.audit.decode(raw, routes(), grid, coef)
        reduced = audit.audit.decode(slim, routes(), grid, coef)
        for a, b in zip(full, reduced, strict=True):
            np.testing.assert_array_equal(a, b)
        expected = audit.audit.src.predict(raw, routes(), raw["transfer"], coef, grid)
        np.testing.assert_array_equal(expected[0], reduced[0])
        np.testing.assert_allclose(expected[1], reduced[1], rtol=0, atol=1e-12)

    def test_capture_and_geometry(self):
        baseline = {"axes": np.eye(6)[:2], "splitAxes": np.eye(6)[2:4]}
        raw = baseline.copy()
        for mode, shape in (
            ("shared", (1024,)),
            ("blank", (128,)),
            ("physical", (3, 128)),
        ):
            raw[mode + "Change"] = np.full(shape, 0 if mode == "blank" else 0.08)
            raw[mode + "StatusChange"] = np.full(
                (*shape, 2), 0 if mode == "blank" else 0.06
            )
        packed = {k: np.stack([v] * 3) for k, v in raw.items()}
        packed["ordinaryError"] = np.arange(6)
        single = audit.capture(packed, 2)
        np.testing.assert_array_equal(single["ordinaryError"], np.arange(6))
        audit.geometry(single, baseline, 0.06)
        for key in ("axes", "sharedStatusChange", "blankChange", "physicalChange"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.geometry({**single, key: single[key] + 0.001}, baseline, 0.06)
        with self.assertRaises(ValueError):
            audit.capture({**packed, "ordinaryError": np.zeros((3, 6))}, 1)

    def test_paired(self):
        side, lang, version = np.indices((3, 64))[1] % 2
        shown = np.stack([lang, 1 - lang, lang, 1 - lang])
        rng = np.random.default_rng(7010)
        values = rng.random((2, 2, 2, 21, 64))
        rate = np.zeros((4, 13, 3, 2, 21, 64))
        for k, t in np.ndindex(4, 64):
            rate[k, 7, 0, ..., t] = values[shown[k, t], k // 2, ..., t]
        score = {
            "rate": rate,
            "paired": values,
            "lang": shown,
            "side": np.stack([side] * 4),
            "version": np.stack([version] * 4),
        }
        np.testing.assert_array_equal(audit.paired(score, side, lang, version), 0)
        for key in ("lang", "paired", "side", "version"):
            bad = {**score, key: score[key].copy()}
            bad[key].flat[5] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.paired(bad, side, lang, version)
