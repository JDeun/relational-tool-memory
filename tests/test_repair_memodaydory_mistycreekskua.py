import unittest

import rtm_repair_memodaydory_cobaltpondlark as r
import rtm_repair_memodaydory_mistycreekskua as own


class Check(unittest.TestCase):
    def test_service(self):
        first = 330966001
        coef = r.model.m.fit(first + 50000, 1)[1]
        models, _curves = r.r.train(first + 60000, coef, 1)
        args = (
            first,
            0,
            r.q.u.KINDS[0],
            False,
            coef,
            r.model.damage(first, 0, r.model.variant(first, 0, 0)),
            models,
        )
        z = own.run(*args, allow=lambda t, _: t == 8)
        self.assertEqual(len(z["audit"]["versions"]), 2)
        self.assertTrue(all(v >= 0 for v in z["audit"]["versions"]))
        self.assertEqual(z["after"]["n"], 12)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])

    def test_control(self):
        import ast
        import inspect

        code = ast.parse(inspect.getsource(own.withdraw))
        self.assertFalse(
            any(isinstance(z, ast.Name) and z.id == "flips" for z in ast.walk(code))
        )
        self.assertFalse(
            any(
                isinstance(z, ast.Attribute)
                and z.attr in {"ask", "first", "second", "grade", "checked"}
                for z in ast.walk(code)
            )
        )
