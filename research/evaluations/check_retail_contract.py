"""Optional policy/implementation audit. Reads upstream text, never imports it."""

import ast
import hashlib
import sys
from pathlib import Path

import rtm_retail as task

TOOLS = "d0a9afdd44dbb1e7b1b4d19e0acf8ba9e3c99db78f775383a4b63fe5b0ccf52a"
POLICY = "2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467"


def audit(code, policy):
    assert hashlib.sha256(code).hexdigest() == TOOLS
    assert hashlib.sha256(policy).hexdigest() == POLICY
    (retail,) = [
        n
        for n in ast.parse(code).body
        if isinstance(n, ast.ClassDef) and n.name == "RetailTools"
    ]
    methods = {n.name: n for n in retail.body if isinstance(n, ast.FunctionDef)}

    def line(name, num, kind):
        (item,) = [n for n in methods[name].body if n.lineno == num]
        assert isinstance(item, kind)
        return item

    modified = line("modify_pending_order_items", 585, ast.Assign)
    assert ast.unparse(modified.targets[0]) == "order.status"
    assert modified.value.value == task.MODIFIED
    pending = line("_is_pending_order", 170, ast.Return).value
    assert (
        isinstance(pending.ops[0], ast.In)
        and ast.unparse(pending.comparators[0]) == "order.status"
    )
    guard = line("modify_pending_order_address", 485, ast.If)
    cancel = line("cancel_pending_order", 209, ast.If)
    assert isinstance(guard.body[0], ast.Raise) and isinstance(
        cancel.body[0], ast.Raise
    )
    assert ast.unparse(guard.test) == "not self._is_pending_order(order)"
    assert (
        isinstance(cancel.test.ops[0], ast.NotEq)
        and ast.unparse(cancel.test.left) == "order.status"
    )
    assert (
        ast.unparse(line("modify_user_address", 698, ast.Assign).targets[0])
        == "user.address"
    )
    assert task.PENDING == pending.left.value == cancel.test.comparators[0].value
    for changed in (False, True):
        r = task.Request("one", "two", "new", "ship")
        session = task.Session(r, changed)
        status = session.get_order_details("one")["status"]
        assert session.execute(0)[1] == (pending.left.value in status)
        assert session.execute(2)[1] == (status == cancel.test.comparators[0].value)
        assert session.execute(1)[0]["orders"] == session.state["orders"]
        assert (task.targets(r, changed, True)[0] == 4) == changed


if __name__ == "__main__":
    base = Path(sys.argv[1])
    audit(
        (base / "src/tau2/domains/retail/tools.py").read_bytes(),
        (base / "data/tau2/domains/retail/policy.md").read_bytes(),
    )
    print(
        "Pinned files and selected status predicates agree with the local projection."
    )
