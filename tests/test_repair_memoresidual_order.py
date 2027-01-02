"""R7753. Independent answers and input constraints without any feature screening."""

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
from rtm_repair_memocontext_order import factory as context_order
from rtm_repair_memocontext_other import factory as context_other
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
from rtm_repair_memoresidual_order import factory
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
        ("Eve in", "Kim in"),
        ("Joe in", "Sam in"),
        ("Ari in", "Mel in"),
        ("Kay in", "Lou in"),
    ),
    (
        ("Fox & Ada", "Fox & Ken"),
        ("Sue & Tim", "Sue & May"),
        ("Ben & Jim", "Ben & Ora"),
        ("Lou & Meg", "Lou & Zoe"),
    ),
    (
        ("Uma + Guy", "Uma + Leo"),
        ("Pia + Kim", "Pia + Art"),
        ("Eli + Ray", "Eli + Ava"),
        ("Bob + Ian", "Bob + Mia"),
    ),
    (
        ("Amy Joe", "Joe Amy"),
        ("Sam Zoe", "Zoe Sam"),
        ("Dan Eva", "Eva Dan"),
        ("Ada Tom", "Tom Ada"),
    ),
    (
        ("Oak, The", "The: Oak"),
        ("Sea, The", "The: Sea"),
        ("Art, The", "The: Art"),
        ("Sky, The", "The: Sky"),
    ),
    (
        ("Fox for Lee", "Fox for Dan"),
        ("Art for Uma", "Art for Sam"),
        ("Oak for Amy", "Oak for Ben"),
        ("New for Max", "New for Ada"),
    ),
    (
        ("art-ink", "art-pen"),
        ("law-act", "law-tax"),
        ("lit-ode", "lit-poe"),
        ("bio-cat", "bio-pet"),
    ),
    (
        ("Sun A. Web", "Ada S. Web"),
        ("May I. Art", "Ian M. Art"),
        ("Fox L. Air", "Leo F. Air"),
        ("Lee S. Tea", "Sue L. Tea"),
    ),
    (
        ("run plan", "run test"),
        ("run pull", "run push"),
        ("run read", "run edit"),
        ("run load", "run save"),
    ),
    (
        ("job api", "job web"),
        ("job dbs", "job git"),
        ("job cdn", "job app"),
        ("job bot", "job lab"),
    ),
    (
        ("maps@main", "main/maps"),
        ("auth@edge", "edge/auth"),
        ("core@demo", "demo/core"),
        ("view@test", "test/view"),
    ),
    (
        ("LIST_ID", "MENU_ID"),
        ("USER_ID", "TABS_ID"),
        ("FILE_ID", "DISK_ID"),
        ("CART_ID", "SALE_ID"),
    ),
    (
        ("red sky", "red sea"),
        ("new hat", "new bag"),
        ("raw egg", "raw ham"),
        ("big box", "big jar"),
    ),
    (("id,by", "to,cc"), ("fr,es", "en,de"), ("eu,ca", "uk,us"), ("os,ip", "db,ui")),
    (
        ("ref sku", "ref tag"),
        ("net url", "net web"),
        ("pay tax", "pay fee"),
        ("key uid", "key who"),
    ),
    (
        ("app_tab", "tab_key"),
        ("web_log", "log_day"),
        ("sys_api", "api_run"),
        ("dev_job", "job_out"),
    ),
    (
        ("SFO/YVR", "SFO/SEA"),
        ("ICN/LAX", "ICN/NRT"),
        ("FRA/ATH", "FRA/VIE"),
        ("LHR/SYD", "LHR/DOH"),
    ),
    (
        ("inn west", "spa west"),
        ("bay east", "jet east"),
        ("bus road", "car road"),
        ("van park", "cab park"),
    ),
    (
        ("eco bag", "eco tea"),
        ("biz kit", "biz pie"),
        ("std box", "std jam"),
        ("vip pet", "vip ham"),
    ),
    (
        ("train oak", "train elm"),
        ("train bay", "train sky"),
        ("train sun", "train sea"),
        ("train ice", "train ash"),
    ),
    (
        ("cup mug", "tea cup"),
        ("ham pie", "egg ham"),
        ("ink pad", "pen ink"),
        ("tie hat", "bag tie"),
    ),
    (
        ("jam sale", "tea sale"),
        ("oat sale", "soy sale"),
        ("fig sale", "nut sale"),
        ("egg sale", "oil sale"),
    ),
    (
        ("bag bun", "tin cup"),
        ("pin pen", "hat box"),
        ("sky sea", "tea jam"),
        ("mug mat", "pie tea"),
    ),
    (
        ("tea bag", "bag tea"),
        ("sun cap", "cap sun"),
        ("wax pin", "pin wax"),
        ("jet car", "car jet"),
    ),
    (
        ("Kim-Dawn", "Dawn-Kim"),
        ("Sam-Moon", "Moon-Sam"),
        ("Joe-Wave", "Wave-Joe"),
        ("Zoe-Echo", "Echo-Zoe"),
    ),
    (
        ("sky layer", "sun layer"),
        ("fog layer", "ink layer"),
        ("ice layer", "mud layer"),
        ("oak layer", "bay layer"),
    ),
    (
        ("play sky", "play ice"),
        ("play box", "play car"),
        ("play sea", "play air"),
        ("play map", "play pen"),
    ),
    (
        ("hall show", "site show"),
        ("seat play", "feed play"),
        ("home news", "chat news"),
        ("room demo", "live demo"),
    ),
    (
        ("max@usa", "max#map"),
        ("eve@eur", "eve#job"),
        ("pat@gbr", "pat#kit"),
        ("joy@aus", "joy#bug"),
    ),
    (
        ("disk time", "wait time"),
        ("link test", "down test"),
        ("flow data", "lost data"),
        ("mail case", "loop case"),
    ),
    (("to:to", "id:id"), ("fr/fr", "en/en"), ("us.us", "eu.eu"), ("az-az", "ox-ox")),
    (
        ("me: sort", "us: wrap"),
        ("me: book", "us: plan"),
        ("me: scan", "us: mail"),
        ("me: read", "us: edit"),
    ),
)


class ResidualOrderTest(unittest.TestCase):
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
                self.assertTrue(name.startswith("ro "))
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
                    self.assertGreaterEqual(len(value), 5)
                    self.assertFalse(any(c.isdigit() for c in value))
                for y in [*calls, *values]:
                    literal = repr(y)
                    self.assertTrue(literal.isprintable() and literal.isascii())
                    self.assertLessEqual(
                        len(literal), 24 if isinstance(y, tuple) else 16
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
            + context_order()
            + context_other()
        ):
            prior_inputs.update(map(repr, inputs))
            prior_names.add(name)
        names = {row[0] for row in factory()}
        args = [repr(x) for row in factory() for x in row[2:]]
        self.assertEqual(len(names), 32)
        self.assertEqual(len(set(args)), 128)
        self.assertFalse(names.intersection(prior_names))
        self.assertEqual(set(args).intersection(prior_inputs), set())
