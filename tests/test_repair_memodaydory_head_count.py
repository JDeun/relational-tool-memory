"""Small synthetic enumerations independent of Dory weights and execution."""

import json
import unittest
from itertools import product

from rtm_repair_memodaydory_head_count import costs


def _count(*axes):
    return sum(1 for _ in product(*(range(k) for k in axes)))


class HeadCountTest(unittest.TestCase):
    def test_dense_operation_enumeration(self):
        # Three unique heads in blocks of two and one, each serving two values.
        result = costs(b=2, t=3, h=3, n=6, d=5, f=2, m=2, block=2)
        for mode, groups, queries in (
            ("parallel", ((0, 1, 2, 3, 4, 5),), 3),
            ("grouped", ((0, 1), (2,)), 3),
            ("lastQuery", ((0, 1), (2,)), 1),
        ):
            stats = result[mode]
            gram = query = residual = keys = 0
            decay, triangular = [], []
            for group in groups:
                size = len(group)
                expanded = size if mode == "parallel" else 2 * size
                gram += _count(2, size, 3, 2, 3, 2, 5)
                query += _count(2, size, queries, 3, 2, 5)
                residual += _count(2, expanded, queries, 3, 2, 2)
                keys += _count(2, size, 3, 2, 5)
                triangular.append(_count(2, expanded, 3, 2, 3, 2))
                decay.append(
                    triangular[-1] if mode == "parallel" else _count(2, size, 2, 3, 3)
                )
            self.assertEqual(stats["keyGramMACs"], gram)
            self.assertEqual(stats["queryKeyMACs"], query)
            self.assertEqual(stats["dotMACs"], gram + query)
            self.assertEqual(stats["attentionResidualMACs"], residual)
            self.assertEqual(stats["maxDecayDistanceElements"], max(decay))
            self.assertEqual(stats["maxTriangularMatrixElements"], max(triangular))
            self.assertEqual(stats["keyElements"], keys)
            self.assertEqual(stats["headBlocks"], len(groups))
            self.assertEqual(stats["triangularSystems"], 12)
            self.assertEqual(stats["systemSize"], 6)
            self.assertEqual(stats["rhsColumns"], 2)

    def test_default_ratios_and_json(self):
        result = costs()
        json.dumps(result, allow_nan=False)
        plain, group, final = (result[k] for k in ("parallel", "grouped", "lastQuery"))
        self.assertEqual(plain["dotMACs"], 12 * group["dotMACs"])
        self.assertEqual(plain["keyElements"], 12 * group["keyElements"])
        self.assertEqual(
            plain["maxDecayDistanceElements"], 36 * group["maxDecayDistanceElements"]
        )
        self.assertEqual(
            plain["maxTriangularMatrixElements"],
            4 * group["maxTriangularMatrixElements"],
        )
        self.assertEqual(plain["maxDecayDistanceShape"], [2, 96, 192, 192])
        self.assertEqual(group["maxDecayDistanceShape"], [2, 2, 12, 64, 64])
        self.assertEqual(group["maxTriangularMatrixShape"], [2, 2, 12, 192, 192])
        self.assertEqual(group["queryKeyMACs"], 64 * final["queryKeyMACs"])
        self.assertEqual(
            group["attentionResidualMACs"], 64 * final["attentionResidualMACs"]
        )
        for key in (
            "keyGramMACs",
            "keyElements",
            "valueElements",
            "maxDecayDistanceElements",
            "maxResidualElements",
            "triangularSystems",
            "systemSize",
            "rhsColumns",
        ):
            self.assertEqual(final[key], group[key])
        self.assertEqual(result["config"]["unique"], 128)
        self.assertEqual(result["convolution"]["vkqChannels"], 11264)

    def test_packed_taps_and_shared_rows(self):
        r = costs(
            b=2, t=4, h=2, n=4, m=3, d=4, f=3, width=5, hidden=7, mid=11, unique=5
        )
        c = r["convolution"]
        channels = _count(3, 4, 3) + _count(3, 2, 4) + _count(2, 4)
        self.assertEqual(c["vkqChannels"], channels)
        self.assertEqual(c["expandedProductMaxElements"], _count(2, 4, channels, 5))
        self.assertEqual(c["paddedElements"], _count(2, 8, channels))
        self.assertEqual(c["tapProductMaxElements"], _count(2, 4, channels))
        p = r["projections"]
        for name, rows in (("fullMACs", 5), ("endpointMACs", 2), ("avoidableMACs", 3)):
            gate = _count(rows, 7, 4, 3)
            mlp = _count(rows, 7, 11)
            self.assertEqual(
                p[name],
                {
                    "z50": gate,
                    "out50": gate,
                    "up51": mlp,
                    "down51": mlp,
                    "total": 2 * gate + 2 * mlp,
                },
            )
        self.assertEqual(
            p["fullMACs"]["total"] - p["endpointMACs"]["total"],
            p["avoidableMACs"]["total"],
        )

    def test_single_token_and_no_sharing(self):
        r = costs(b=1, t=1, h=3, n=3, block=8, width=1, unique=1)
        for key in (
            "dotMACs",
            "attentionResidualMACs",
            "keyElements",
        ):
            self.assertEqual(r["parallel"][key], r["grouped"][key])
        self.assertEqual(r["grouped"]["maxTriangularMatrixElements"], 2 * 3 * 3)
        self.assertEqual(r["grouped"], r["lastQuery"])
        r1 = costs(h=1, n=7, block=9)
        self.assertEqual(r1["grouped"]["maxValueHeadsPerBlock"], 4)
        self.assertEqual(r1["grouped"]["maxDecayDistanceShape"], [2, 1, 4, 64, 64])
        self.assertFalse(any(r["projections"]["avoidableMACs"].values()))
        c = r["convolution"]
        self.assertEqual(c["expandedProductMaxElements"], c["tapProductMaxElements"])

    def test_no_integer_overflow(self):
        r = costs(t=2**32)
        self.assertGreater(r["parallel"]["keyGramMACs"], 2**63)
        json.dumps(r, allow_nan=False)

    def test_reject_malformed(self):
        for name in costs()["config"]:
            for bad in (0, -1, True, 1.1, "2"):
                with self.assertRaises(ValueError):
                    costs(**{name: bad})
        for args in ({"h": 5}, {"h": 97}, {"unique": 129}, {"unique": 1}):
            with self.assertRaises(ValueError):
                costs(**args)


if __name__ == "__main__":
    unittest.main()
