"""R7771. Independent answers and input constraints without any feature screening."""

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
from rtm_repair_memoeditmap_order import factory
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
from rtm_repair_memoresidual_order import factory as residual_order
from rtm_repair_memoresidual_other import factory as residual_other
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
        ("--mode fast", "--mode=fast"),
        ("--host prod", "--host=prod"),
        ("--user alex", "--user=alex"),
        ("--root logs", "--root=logs"),
    ),
    (
        ("-v -q -n", "-n -q -v"),
        ("-x -z -f", "-f -x -z"),
        ("-l -a -h", "-a -h -l"),
        ("-r -s -i", "-i -r -s"),
    ),
    (
        ("sync src dst", "sync dst src"),
        ("sync dev lab", "sync lab dev"),
        ("sync cdn web", "sync web cdn"),
        ("sync tmp out", "sync out tmp"),
    ),
    (
        ("lint || test", "lint && test"),
        ("pull || make", "pull && make"),
        ("pack || ship", "pack && ship"),
        ("load || save", "load && save"),
    ),
    (
        ("-qa -vf", "eng usa"),
        ("-pr -hx", "dbs eur"),
        ("-tf -xz", "gbr log"),
        ("-la -sq", "app ger"),
    ),
    (
        ("cat | sed", "sed | tee"),
        ("git | awk", "awk | fmt"),
        ("cut | awk", "awk | tee"),
        ("seq | rev", "rev | cat"),
    ),
    (
        ("'my dir/a'", '"my dir/a"'),
        ("'qa box/s'", '"qa box/s"'),
        ("'ui app/b'", '"ui app/b"'),
        ("'io log/x'", '"io log/x"'),
    ),
    (
        ("run web:lint", "run lint:web"),
        ("run app:test", "run test:app"),
        ("run lib:pack", "run pack:lib"),
        ("run doc:html", "run html:doc"),
    ),
    (
        ("app.cart", "app/cart"),
        ("lib.user", "lib/user"),
        ("web.form", "web/form"),
        ("pkg.core", "pkg/core"),
    ),
    (
        ("job.ts", "web.js"),
        ("app.js", "kit.ts"),
        ("run.py", "lib.rs"),
        ("map.md", "doc.go"),
    ),
    (
        ("tab.spec.ts", "tab.mock.ts"),
        ("map.spec.js", "map.mock.js"),
        ("run.spec.py", "run.mock.py"),
        ("net.spec.rs", "net.mock.rs"),
    ),
    (
        ("lib/cli", "src/cli"),
        ("web/faq", "doc/faq"),
        ("log/api", "tmp/api"),
        ("bin/job", "app/job"),
    ),
    (
        ("APP_LOG=off", "app-log=off"),
        ("WEB_DEV=yes", "web-dev=yes"),
        ("SYS_TMP=ram", "sys-tmp=ram"),
        ("JOB_RUN=now", "job-run=now"),
    ),
    (
        ("font=mono", "font=sans"),
        ("mode=fast", "mode=safe"),
        ("site=east", "site=west"),
        ("team=blue", "team=gold"),
    ),
    (("ui,db", "ip,os"), ("fr,de", "us,uk"), ("mq,vm", "io,fs"), ("ad,ml", "ar,vr")),
    (
        ("db=a io=b", "db=c io=b"),
        ("os=p ui=k", "os=p ui=v"),
        ("en=t fr=m", "en=z fr=m"),
        ("fs=f ip=u", "fs=r ip=u"),
    ),
    (
        ("api-key", "api-tag"),
        ("log-dir", "log-src"),
        ("css-url", "css-ref"),
        ("app-env", "app-cfg"),
    ),
    (
        ("app / log-tag", "app-log / tag"),
        ("web / map-pin", "web-map / pin"),
        ("job / run-end", "job-run / end"),
        ("cli / msg-out", "cli-msg / out"),
    ),
    (
        ("old-red", "red-box"),
        ("run-app", "app-now"),
        ("hot-new", "new-fix"),
        ("low-cpu", "cpu-use"),
    ),
    (
        ("FLOW_ID", "ID_FLOW"),
        ("NEXT_DB", "DB_NEXT"),
        ("TEMP_IO", "IO_TEMP"),
        ("USER_IP", "IP_USER"),
    ),
    (
        ("GET ERR", "ERR ACK"),
        ("PUT ERR", "ERR END"),
        ("SET ERR", "ERR DEL"),
        ("RUN ERR", "ERR LOG"),
    ),
    (
        ("tag=net", "tag=app"),
        ("tag=dns", "tag=api"),
        ("tag=cli", "tag=dev"),
        ("tag=job", "tag=sys"),
    ),
    (
        ("app api", "api app"),
        ("web cdn", "cdn web"),
        ("svc job", "job svc"),
        ("bot cli", "cli bot"),
    ),
    (
        ("*** on web", "ada on ***"),
        ("*** on box", "lee on ***"),
        ("*** on rig", "max on ***"),
        ("*** on mac", "eve on ***"),
    ),
    (
        ("us,en;fr,ca", "us,fr;en,ca"),
        ("ip,ui;db,os", "ip,db;ui,os"),
        ("ny,la;sf,dc", "ny,sf;la,dc"),
        ("gb,uk;de,fr", "gb,de;uk,fr"),
    ),
    (
        ("a=ok,x=no", "x=no,a=ok"),
        ("b=up,c=dn", "c=dn,b=up"),
        ("w=us,y=uk", "y=uk,w=us"),
        ("g=on,k=no", "k=no,g=on"),
    ),
    (
        ("sun,sun,mon", "sun,mon,mon"),
        ("red,red,tan", "red,tan,tan"),
        ("low,low,med", "low,med,med"),
        ("new,new,old", "new,old,old"),
    ),
    (
        ("row id", "row ui"),
        ("row fr", "row uk"),
        ("row db", "row io"),
        ("row os", "row ip"),
    ),
    (
        ("new tag", "new key"),
        ("old api", "new api"),
        ("run one", "run two"),
        ("use app", "app now"),
    ),
    (
        ("dev/api", "rel/api"),
        ("hot/web", "fix/web"),
        ("old/job", "new/job"),
        ("src/app", "dst/app"),
    ),
    (
        ("lint + test", "test + pack"),
        ("make + test", "test + ship"),
        ("pull + test", "test + push"),
        ("load + test", "test + save"),
    ),
    (
        ("pkg api", "log web"),
        ("tab nav", "doc lib"),
        ("cli cfg", "out run"),
        ("sys net", "dev job"),
    ),
)


class EditMapOrderTest(unittest.TestCase):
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
                self.assertTrue(name.startswith("eo "))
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
            + residual_order()
            + residual_other()
        ):
            prior_inputs.update(map(repr, inputs))
            prior_names.add(name)
        names = {row[0] for row in factory()}
        args = [repr(x) for row in factory() for x in row[2:]]
        self.assertEqual(len(names), 32)
        self.assertEqual(len(set(args)), 128)
        self.assertFalse(names.intersection(prior_names))
        self.assertEqual(set(args).intersection(prior_inputs), set())
