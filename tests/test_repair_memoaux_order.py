"""R7641. Independent answers and input constraints without any feature screening."""

import ast
import unittest

from rtm_repair_apimemo_numeric import entries as first_numeric
from rtm_repair_apimemo_text import entries as first_text
from rtm_repair_memoaux_order import factory
from rtm_repair_memobind_numeric import entries as third_numeric
from rtm_repair_memobind_text import entries as third_text
from rtm_repair_memobranch_order import entries as fifth_order
from rtm_repair_memobranch_other import entries as fifth_other
from rtm_repair_memocenter_order import entries as eighth_order
from rtm_repair_memocenter_other import entries as eighth_other
from rtm_repair_memofeedback_order import entries as seventh_order
from rtm_repair_memofeedback_other import entries as seventh_other
from rtm_repair_memofit_order import entries as eleventh_order
from rtm_repair_memofit_other import entries as eleventh_other
from rtm_repair_memofrozen_order import entries as sixth_order
from rtm_repair_memofrozen_other import entries as sixth_other
from rtm_repair_memojoin_order import factory as join_order
from rtm_repair_memojoin_other import factory as join_other
from rtm_repair_memolearn_numeric import entries as second_numeric
from rtm_repair_memolearn_text import entries as second_text
from rtm_repair_memopos_control import entries as fourth_control
from rtm_repair_memopos_sequence import entries as fourth_sequence
from rtm_repair_memoselect_order import entries as ninth_order
from rtm_repair_memoselect_other import entries as ninth_other
from rtm_repair_memosigned_order import entries as tenth_order
from rtm_repair_memosigned_other import entries as tenth_other

# Manual results in past-left, query-left, past-right and query-right order.
EXPECTED = (
    (("pr", "mo"), ("es", "va"), ("ew", "ti"), ("dp", "oa")),
    (("ea", "bw"), ("oi", "bl"), ("or", "sd"), ("at", "pe")),
    (("na", "ob"), ("es", "af"), ("ss", "ed"), ("we", "ns")),
    (("ni", "mn"), ("na", "wo"), ("ka", "bu"), ("re", "te")),
    (("greap", "epgar"), ("bkcri", "kbrci"), ("emfal", "fleam"), ("cdluo", "dculo")),
    (
        ("palent", "apeltn"),
        ("agrdne", "gadren"),
        ("witner", "iwntre"),
        ("rceatp", "craept"),
    ),
    (("na", "td"), ("ng", "sp"), ("gt", "mn"), ("ok", "ce")),
    (
        ("svlire", "islevr"),
        ("ocpepr", "cppore"),
        ("baekst", "sabkte"),
        ("ahemmr", "hmamre"),
    ),
    (("by/ax", "cz/by"), ("db/ui", "os/db"), ("to/in", "up/to"), ("it/qa", "hr/it")),
    (("en/ca", "ca/en"), ("de/ch", "ch/de"), ("sv/fi", "fi/sv"), ("ko/cn", "cn/ko")),
    (("ab.ce", "ab.df"), ("go.pj", "go.ys"), ("eu.bn", "eu.el"), ("la.ns", "la.yf")),
    (
        ("r/v/rs", "ri/v/r"),
        ("s/c/et", "so/c/e"),
        ("b/l/et", "ba/l/e"),
        ("a/c/or", "an/c/o"),
    ),
    (("*+xyz", "+x*yz"), ("/-abc", "-a/bc"), ("+*pqr", "*p+qr"), ("-/jkl", "/j-kl")),
    (("gh+i/", "ghi/+"), ("de-f*", "def*-"), ("uv*w+", "uvw+*"), ("st/r-", "str-/")),
    (
        ("(b*c)-d", "b*(c-d)"),
        ("(n+q)/r", "n+(q/r)"),
        ("(i-l)+m", "i-(l+m)"),
        ("(e/f)*g", "e/(f*g)"),
    ),
    (("*+adk", "ad+k*"), ("/-zmg", "zm-g/"), ("-*vws", "vw*s-"), ("+/opq", "op/q+")),
    (("ol..", "..ve"), ("ce..", "..ar"), ("ma..", "..le"), ("bi..", "..ch")),
    (
        ("aj-bell", "bell-aj"),
        ("bt-ross", "ross-bt"),
        ("kl-park", "park-kl"),
        ("jr-ford", "ford-jr"),
    ),
    (
        ("re_fox", "red_fo"),
        ("ho_pot", "hot_po"),
        ("do_bed", "dog_be"),
        ("bi_sky", "big_sk"),
    ),
    (
        ("***:uvw", "abc:***"),
        ("***:xyz", "def:***"),
        ("***:qrs", "ghi:***"),
        ("***:nop", "jkl:***"),
    ),
    (
        ("a1c2d3", "d3c2a1"),
        ("x1p2r3", "r3p2x1"),
        ("n2t4b7", "b7t4n2"),
        ("j1y3g9", "g9y3j1"),
    ),
    (("mbar", "rabm"), ("inep", "peni"), ("baot", "toab"), ("sked", "deks")),
    (
        ("bodylz", "bolzdy"),
        ("cqmnjr", "mnjrcq"),
        ("fuezlv", "lvfuez"),
        ("fkaypo", "pofkay"),
    ),
    (
        ("magrut", "turgam"),
        ("pantry", "yrtnap"),
        ("fedlor", "roldef"),
        ("cicrus", "surcic"),
    ),
    (("tut", "tre"), ("car", "crt"), ("but", "btn"), ("rab", "rbt")),
    (
        ("hockey", "keyoch"),
        ("salmon", "monals"),
        ("dragon", "gonrad"),
        ("kitten", "tenitk"),
    ),
    (
        ("forewl", "flwero"),
        ("slrevi", "siverl"),
        ("boeznr", "brnzeo"),
        ("mrelba", "mabler"),
    ),
    (
        ("plnaet", "patlen"),
        ("witner", "wnriet"),
        ("bukcet", "bctuek"),
        ("pikcle", "pceilk"),
    ),
    (
        ("a[bcd]e", "ab(c)de"),
        ("f[ghi]j", "fg(h)ij"),
        ("k[lmn]o", "kl(m)no"),
        ("p[qrs]t", "pq(r)st"),
    ),
    (
        ("a[ef]d[bc]g", "g[bc]d[ef]a"),
        ("h[lm]k[ij]n", "n[ij]k[lm]h"),
        ("o[st]r[pq]u", "u[pq]r[st]o"),
        ("v[za]y[wx]b", "b[wx]y[za]v"),
    ),
    (
        ("bee<catcat>", "beebee<cat>"),
        ("ant<bugbug>", "antant<bug>"),
        ("kit<foxfox>", "kitkit<fox>"),
        ("cow<henhen>", "cowcow<hen>"),
    ),
    (
        ("{ab}cdef", "abcd{ef}"),
        ("{gh}ijkl", "ghij{kl}"),
        ("{mn}opqr", "mnop{qr}"),
        ("{st}uvwx", "stuv{wx}"),
    ),
)


class AuxOrderTest(unittest.TestCase):
    def test_all_answers_and_inverse_execution_order(self):
        for row, manual in zip(factory(), EXPECTED, strict=True):
            name, (left, right), *calls = row
            with self.subTest(task=name):
                actual = tuple((left(*x), right(*x)) for x in calls)
                self.assertEqual(actual, manual)
                self.assertEqual(
                    tuple((right(*x), left(*x)) for x in calls),
                    tuple((b, a) for a, b in manual),
                )

    def test_display_constraints(self):
        panel = factory()
        self.assertIsInstance(panel, tuple)
        self.assertEqual(len(panel), 32)
        for name, ops, *calls in panel:
            with self.subTest(task=name):
                self.assertEqual(len(ops), 2)
                self.assertEqual(len(calls), 4)
                for x in calls:
                    self.assertIsInstance(x, tuple)
                    self.assertTrue(
                        any(
                            isinstance(t, str) and any(c.isalpha() for c in t)
                            for t in x
                        )
                    )
                values = [f(*x) for x in calls for f in ops]
                self.assertEqual(len(set(map(repr, values))), 8)
                self.assertEqual(len(set(map(type, values))), 1)
                self.assertEqual(len({len(repr(y)) for y in values}), 1)
                for y in [*calls, *values]:
                    literal = repr(y)
                    self.assertTrue(literal.isprintable() and literal.isascii())
                    self.assertLessEqual(
                        len(literal), 28 if isinstance(y, tuple) else 18
                    )
                    self.assertEqual(ast.literal_eval(literal), y)

    def test_disjoint_panels(self):
        from rtm_repair_memoprobe_order import factory as old_order
        from rtm_repair_memoprobe_other import factory as old_other

        old = (
            first_numeric()
            + first_text()
            + second_numeric()
            + second_text()
            + third_numeric()
            + third_text()
            + fourth_sequence()
            + fourth_control()
            + fifth_order()
            + fifth_other()
            + sixth_order()
            + sixth_other()
            + seventh_order()
            + seventh_other()
            + eighth_order()
            + eighth_other()
            + ninth_order()
            + ninth_other()
            + tenth_order()
            + tenth_other()
            + eleventh_order()
            + eleventh_other()
        )

        prior_inputs = {row[0] for pair in old for row in pair[2:]}
        prior_names = {name for pair in old for name in pair[:2]}
        for names, _, *inputs in old_order() + old_other():
            prior_names.update(names)
            prior_inputs.update(map(repr, inputs))
        for name, _, *inputs in join_order() + join_other():
            prior_inputs.update(map(repr, inputs))
            prior_names.add(name)
        names = {row[0] for row in factory()}
        args = [repr(x) for row in factory() for x in row[2:]]
        self.assertEqual(len(names), 32)
        self.assertEqual(len(set(args)), 128)
        self.assertFalse(names.intersection(prior_names))
        self.assertEqual(set(args).intersection(prior_inputs), set())
