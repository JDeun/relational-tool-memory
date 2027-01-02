import unittest

from rtm_lib_audit import audit

ALPHA = "aaaaaaaa-0000-0000-0000-000000000001"
BETA = "bbbbbbbb-0000-0000-0000-000000000002"


def versions(*labels):
    return "\n".join(f'["{s}"]' for s in labels).encode()


def dep(key, name="Alpha", value=ALPHA):
    return f'["{key}"]\n{name} = "{value}"\n'.encode()


class RegistryAudit(unittest.TestCase):
    def test_half_open_range(self):
        v = versions("0.9.0", "0.8.999", "0.7.0", "0.6.99", "0.8.0")
        self.assertEqual(
            audit(v, dep(" v0.7 - v0.8 ")),
            {
                (0, 6, 99): (),
                (0, 7, 0): (ALPHA,),
                (0, 8, 0): (ALPHA,),
                (0, 8, 999): (ALPHA,),
                (0, 9, 0): (),
            },
        )

    def test_equal_lower_with_different_precision(self):
        v = versions("1.2.0", "1.2.1", "1.3.0")
        exact = audit(v, dep("1.2.0"))
        minor = audit(v, dep("1.2"))
        self.assertEqual(exact, audit(v, dep("1.2-1.2.0")))
        self.assertEqual(minor, audit(v, dep("1.2.0-1.2")))
        self.assertEqual(list(exact.values()), [(ALPHA,), (), ()])
        self.assertEqual(list(minor.values()), [(ALPHA,), (ALPHA,), ()])

    def test_aliases_and_unbounded_ranges(self):
        v = versions("0.0.0", "1.4.3", "2.0.0")
        d = (
            dep("*", "Dates", BETA.upper())
            + dep("1.4.3-*")
            + dep("1-2", "Alias", BETA)
            + dep("0", "julia", ALPHA)
        )
        self.assertEqual(
            list(audit(v, d).values()), [(BETA,), (ALPHA, BETA), (ALPHA, BETA)]
        )

    def test_filter_and_empty_graph(self):
        v = versions(
            "1.2", "1.0.1+2", "1.1.0-rc1", "01.0.0", "1.00.0", "1.0.01", "1.0.0"
        )
        v += b'\nyanked = false\n["2.3.4"]\nyanked = true'
        self.assertEqual(audit(v, b""), {(1, 0, 0): ()})

    def test_reject_same_name_on_same_release(self):
        v = versions("1.2.0")
        for other in (ALPHA, BETA):
            with self.assertRaises(ValueError):
                audit(v, dep("1") + dep("1.2.0", "Alpha", other))

    def test_invalid_inputs(self):
        v = versions("0.1.0")
        for s in ("^0.1", "1.0.0.0", "1-2-3", "0.7-", "1, 2", "4294967296"):
            with self.subTest(s=s), self.assertRaises(ValueError):
                audit(v, dep(s))
        with self.assertRaises(ValueError):
            audit(v, dep("1", value="not-a-uuid"))
        with self.assertRaises(TypeError):
            audit(v + b'\nyanked = "false"', b"")
