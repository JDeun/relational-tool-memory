"""R7704. Independent answers and input constraints without any feature screening."""

import ast
import unittest

from rtm_repair_apimemo_numeric import entries as first_numeric
from rtm_repair_apimemo_text import entries as first_text
from rtm_repair_memoaux_order import factory as aux_order
from rtm_repair_memoaux_other import factory as aux_other
from rtm_repair_memobind_numeric import entries as third_numeric
from rtm_repair_memobind_text import entries as third_text
from rtm_repair_memobranch_order import entries as fifth_order
from rtm_repair_memobranch_other import entries as fifth_other
from rtm_repair_memocenter_order import entries as eighth_order
from rtm_repair_memocenter_other import entries as eighth_other
from rtm_repair_memofactor_order import factory as factor_order
from rtm_repair_memofactor_other import factory as factor_other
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
from rtm_repair_memonumeric_order import factory as numeric_order
from rtm_repair_memonumeric_other import factory as numeric_other
from rtm_repair_memopolar_order import factory
from rtm_repair_memopos_control import entries as fourth_control
from rtm_repair_memopos_sequence import entries as fourth_sequence
from rtm_repair_memoselect_order import entries as ninth_order
from rtm_repair_memoselect_other import entries as ninth_other
from rtm_repair_memosigned_order import entries as tenth_order
from rtm_repair_memosigned_other import entries as tenth_other
from rtm_repair_memosymmetry_order import factory as symmetry_order
from rtm_repair_memosymmetry_other import factory as symmetry_other

# Manual results in past-left, query-left, past-right and query-right order.
EXPECTED = (
    (("api", "get"), ("cdn", "img"), ("app", "run"), ("lab", "log")),
    (("abc", "cba"), ("kmq", "qmk"), ("stv", "vts"), ("dnp", "pdn")),
    (
        ("/ui#up", "/ui?en"),
        ("/db#id", "/db?ro"),
        ("/os#go", "/os?rc"),
        ("/ai#ml", "/ai?qa"),
    ),
    (("/a/x", "/b/x"), ("/n/w", "/e/w"), ("/m/z", "/y/z"), ("/q/l", "/c/l")),
    (("dns", "net"), ("cpu", "sys"), ("cli", "cmd"), ("faq", "doc")),
    (
        ("ui/web", "ui_web"),
        ("io/map", "io_map"),
        ("db/sql", "db_sql"),
        ("tx/out", "tx_out"),
    ),
    (
        ("lib/arm.o", "arm/lib.o"),
        ("run/mac.o", "mac/run.o"),
        ("kit/win.o", "win/kit.o"),
        ("sys/dev.o", "dev/sys.o"),
    ),
    (
        ("db.bak.ini", "db.ini.bak"),
        ("ui.bak.css", "ui.css.bak"),
        ("wk.bak.log", "wk.log.bak"),
        ("os.bak.cfg", "os.cfg.bak"),
    ),
    (("qmx", "qox"), ("brp", "wrp"), ("fhy", "fhj"), ("fla", "flu")),
    (("$b", "fr"), ("$d", "us"), ("$f", "jp"), ("$j", "mx")),
    (("a", "n"), ("w", "k"), ("f", "r"), ("m", "y")),
    (
        ("SYS=dev", "sys=dev"),
        ("CFG=hot", "cfg=hot"),
        ("JOB=run", "job=run"),
        ("LOG=err", "log=err"),
    ),
    (("ran", "run"), ("sat", "cat"), ("bag", "bat"), ("ted", "red")),
    (("fix", "dev"), ("new", "old"), ("tmp", "rel"), ("hot", "web")),
    (
        ("ui:fix", "jo:fix"),
        ("os:new", "ka:new"),
        ("db:log", "bo:log"),
        ("qa:doc", "su:doc"),
    ),
    (("api", "lib"), ("run", "log"), ("src", "kit"), ("web", "mac")),
    (("ag", "un"), ("ry", "jq"), ("sv", "hp"), ("cw", "et")),
    (("api", "bad"), ("sys", "run"), ("cdn", "hit"), ("job", "end")),
    (
        ("***@box", "ann@***"),
        ("***@lab", "max@***"),
        ("***@dev", "kai@***"),
        ("***@ops", "kim@***"),
    ),
    (("ap", "pa"), ("qm", "mq"), ("bt", "tb"), ("sy", "ys")),
    (("do,up", "go,on"), ("ls,in", "cp,to"), ("rm,of", "mv,at"), ("pk,db", "ci,ui")),
    (("a b", "x y"), ("u v", "t r"), ("p i", "w z"), ("s c", "g n")),
    (("qt", "fl"), ("az", "mo"), ("gx", "dr"), ("iv", "tu")),
    (("raw", "bin"), ("src", "obj"), ("txt", "pdf"), ("log", "csv")),
    (("abdc", "abcd"), ("txzy", "txyz"), ("mqal", "mqla"), ("fdcu", "fduc")),
    (("qw", "pb"), ("wz", "hy"), ("ts", "gh"), ("kp", "vj")),
    (("ku", "mq"), ("ac", "by"), ("hn", "kr"), ("il", "pt")),
    (("uri", "url"), ("rec", "row"), ("bar", "nav"), ("cfg", "env")),
    (("Run", "cli"), ("Map", "geo"), ("Key", "ref"), ("Log", "out")),
    (("tar", "zip"), ("put", "get"), ("new", "hot"), ("dir", "pwd")),
    (("ar", "ms"), ("bt", "vc"), ("gk", "jl"), ("zy", "uo")),
    (("id|db", "xy|us"), ("os|ip", "ui|uk"), ("to|cc", "jo|sy"), ("in|io", "ca|rw")),
)


class PolarOrderTest(unittest.TestCase):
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
                    self.assertTrue(all(isinstance(t, str) for t in x))
                    self.assertTrue(any(c.isalpha() for c in "".join(x)))
                    self.assertFalse(any(c.isdigit() for c in "".join(x)))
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
        for name, _, *inputs in (
            join_order()
            + join_other()
            + aux_order()
            + aux_other()
            + numeric_order()
            + numeric_other()
            + symmetry_order()
            + symmetry_other()
            + factor_order()
            + factor_other()
        ):
            prior_inputs.update(map(repr, inputs))
            prior_names.add(name)
        names = {row[0] for row in factory()}
        args = [repr(x) for row in factory() for x in row[2:]]
        self.assertEqual(len(names), 32)
        self.assertEqual(len(set(args)), 128)
        self.assertFalse(names.intersection(prior_names))
        self.assertEqual(set(args).intersection(prior_inputs), set())
