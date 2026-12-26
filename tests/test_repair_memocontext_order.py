"""R7737. Independent answers and input constraints without any feature screening."""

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
from rtm_repair_memocontext_order import factory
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
from rtm_repair_memopolar_order import factory as polar_order
from rtm_repair_memopolar_other import factory as polar_other
from rtm_repair_memopos_control import entries as fourth_control
from rtm_repair_memopos_sequence import entries as fourth_sequence
from rtm_repair_memoselect_order import entries as ninth_order
from rtm_repair_memoselect_other import entries as ninth_other
from rtm_repair_memoselective_order import factory as selective_order
from rtm_repair_memoselective_other import factory as selective_other
from rtm_repair_memosigned_order import entries as tenth_order
from rtm_repair_memosigned_other import entries as tenth_other
from rtm_repair_memosymmetry_order import factory as symmetry_order
from rtm_repair_memosymmetry_other import factory as symmetry_other

# Manual results in past-left, query-left, past-right and query-right order.
EXPECTED = (
    (
        ("fwd:budget", "ops:budget"),
        ("ask:sample", "lab:sample"),
        ("new:poster", "art:poster"),
        ("fix:layout", "web:layout"),
    ),
    (
        ("dev lab", "ads fun"),
        ("job pay", "car bus"),
        ("sun gym", "pet vet"),
        ("law bar", "map tax"),
    ),
    (
        ("to kim", "to ops"),
        ("to joe", "to dev"),
        ("to ann", "to lab"),
        ("to bob", "to art"),
    ),
    (("news", "jobs"), ("chat", "help"), ("work", "home"), ("junk", "task")),
    (
        ("pale mode", "dark mode"),
        ("safe mode", "fast mode"),
        ("warm mode", "cool mode"),
        ("test mode", "live mode"),
    ),
    (("en-US", "en-GB"), ("fr-CA", "fr-FR"), ("es-MX", "es-AR"), ("de-DE", "de-AT")),
    (
        ("tan sky", "red tan"),
        ("ink sea", "ash ink"),
        ("fog ice", "sun fog"),
        ("oak mud", "dew oak"),
    ),
    (("auto", "none"), ("lite", "full"), ("soft", "hard"), ("bold", "thin")),
    (
        ("Amy S.", "Sun A."),
        ("Jay K.", "Kim J."),
        ("Leo F.", "Fox L."),
        ("Ada R.", "Ray A."),
    ),
    (
        ("Ali @art", "Ali @lab"),
        ("Ian @tax", "Ian @law"),
        ("Eva @vet", "Eva @pet"),
        ("Tom @eng", "Tom @ops"),
    ),
    (
        ("Lou signs", "Kay signs"),
        ("May signs", "Jim signs"),
        ("Ben signs", "Sol signs"),
        ("Rio signs", "Max signs"),
    ),
    (
        ("Joe, Ada", "Ada, Joe"),
        ("Zoe, Tim", "Tim, Zoe"),
        ("Sam, Pam", "Pam, Sam"),
        ("Vic, Ann", "Ann, Vic"),
    ),
    (("plan", "test"), ("edit", "send"), ("hold", "ship"), ("open", "done")),
    (
        ("tag & bag", "cut & sew"),
        ("dry & wax", "mix & dye"),
        ("buy & box", "map & bid"),
        ("fix & log", "run & zip"),
    ),
    (
        ("pack then mail", "mail then pack"),
        ("send then scan", "scan then send"),
        ("copy then move", "move then copy"),
        ("sort then load", "load then sort"),
    ),
    (
        ("Unit check", "Pass check"),
        ("Lint check", "Warn check"),
        ("Docs check", "Fail check"),
        ("Link check", "Skip check"),
    ),
    (
        ("tea mint", "mint tea"),
        ("pie lime", "lime pie"),
        ("jam pear", "pear jam"),
        ("bun milk", "milk bun"),
    ),
    (("rice", "milk"), ("bean", "cake"), ("herb", "salt"), ("tuna", "pear")),
    (
        ("hot yam", "hot ham"),
        ("dry ale", "dry tea"),
        ("red fig", "red pea"),
        ("raw eel", "raw cod"),
    ),
    (
        ("desk mart", "desk pine"),
        ("desk cafe", "desk rose"),
        ("desk deli", "desk fern"),
        ("desk mall", "desk sage"),
    ),
    (
        ("Tue AM", "Wed AM"),
        ("Wed PM", "Fri PM"),
        ("Fri AM", "Sun AM"),
        ("Mon PM", "Thu PM"),
    ),
    (("Feb", "May"), ("Mar", "Dec"), ("Jun", "Sep"), ("Jan", "Oct")),
    (
        ("east wing blue", "blue wing east"),
        ("gold wing west", "west wing gold"),
        ("rose wing main", "main wing rose"),
        ("rear wing mint", "mint wing rear"),
    ),
    (
        ("Jo: call", "Al: call"),
        ("Ed: plan", "Bo: plan"),
        ("Ty: golf", "Mo: golf"),
        ("Li: demo", "Su: demo"),
    ),
    (
        ("api/job/log", "api.job.log"),
        ("svc/map/pin", "svc.map.pin"),
        ("app/tab/key", "app.tab.key"),
        ("web/doc/tag", "web.doc.tag"),
    ),
    (
        ("Save Form", "Form Save"),
        ("Load Cart", "Cart Load"),
        ("Edit User", "User Edit"),
        ("Show Menu", "Menu Show"),
    ),
    (
        ("ship/new-form", "demo/new-form"),
        ("ship/red-menu", "demo/red-menu"),
        ("ship/top-news", "demo/top-news"),
        ("ship/map-view", "demo/map-view"),
    ),
    (
        ("ui:main", "ui:edge"),
        ("db:lite", "db:full"),
        ("io:prod", "io:test"),
        ("os:safe", "os:next"),
    ),
    (
        ("new site", "new page"),
        ("ship now", "send now"),
        ("say wait", "say stop"),
        ("team day", "play day"),
    ),
    (
        ("red tea", "hot pot"),
        ("sea air", "sun set"),
        ("wet mud", "ice box"),
        ("new van", "old car"),
    ),
    (
        ("Save now?", "Save now."),
        ("Open map?", "Open map."),
        ("Find key?", "Find key."),
        ("Hide bar?", "Hide bar."),
    ),
    (
        ("Art news", "Lab news"),
        ("Map news", "Ops news"),
        ("Law news", "Tax news"),
        ("Pet news", "Vet news"),
    ),
)


class ContextOrderTest(unittest.TestCase):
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
                    self.assertTrue(
                        any(not c.isalnum() and not c.isspace() for c in "".join(x))
                    )
                values = [f(*x) for x in calls for f in ops]
                self.assertEqual(len(set(map(repr, values))), 8)
                self.assertEqual(len(set(map(type, values))), 1)
                self.assertEqual(len({len(repr(y)) for y in values}), 1)
                for value in values:
                    self.assertGreaterEqual(sum(c.isalpha() for c in value), 3)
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
            + polar_order()
            + polar_other()
            + selective_order()
            + selective_other()
        ):
            prior_inputs.update(map(repr, inputs))
            prior_names.add(name)
        names = {row[0] for row in factory()}
        args = [repr(x) for row in factory() for x in row[2:]]
        self.assertEqual(len(names), 32)
        self.assertEqual(len(set(args)), 128)
        self.assertFalse(names.intersection(prior_names))
        self.assertEqual(set(args).intersection(prior_inputs), set())
