"""R8020. Exact positional formula reuse, independent of tool outputs or scores."""

import ast
from copy import deepcopy
from pathlib import Path

import numpy as np

# R8002 uses first.pairs() followed by second.pairs(), in source order.
SOURCES = {
    run: tuple(f"rtm_repair_memo{name}_{part}.py" for part in ("first", "second"))
    for run, name in (
        (7804, "field"),
        (7822, "calc"),
        (7840, "pick"),
        (7858, "revise"),
        (7882, "precise"),
        (7900, "masknum"),
        (7930, "persist"),
        (7966, "transfercheck"),
        (7981, "gatehold"),
        (8002, "witness"),
    )
}


def canonicalize(expression):
    """Rename lambda parameters only. Preserve arity, positions and syntax."""
    if isinstance(expression, str):
        expression = ast.parse(expression, mode="eval").body
    if not isinstance(expression, ast.Lambda):
        raise TypeError("Expected a tool lambda")
    node = deepcopy(expression)
    args = node.args
    if args.defaults or args.kwonlyargs or args.kwarg or args.posonlyargs:
        raise ValueError("Expected plain positional parameters or *args")
    parameters = [*args.args]
    if args.vararg:
        parameters.append(args.vararg)
    # The marker cannot collide with a free Python identifier.
    names = {arg.arg: f"${i}" for i, arg in enumerate(parameters)}
    for arg in parameters:
        arg.arg = names[arg.arg]
    for part in ast.walk(node.body):
        if isinstance(part, ast.Lambda):
            raise TypeError("Nested lambdas are outside the panel grammar")
        if isinstance(part, ast.Name) and part.id in names:
            if not isinstance(part.ctx, ast.Load):
                raise ValueError("Rebound tool parameter")
            part.id = names[part.id]
    return ast.dump(node, include_attributes=False)


def _panel(run):
    """Inspect the literal implementation pairs without importing the tools."""
    pairs = []
    for name in SOURCES[run]:
        path = Path(__file__).with_name(name)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=name)
        (factory,) = [
            f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "pairs"
        ]
        result = factory.body[-1]
        if not isinstance(result, ast.Return) or not isinstance(
            result.value, ast.Tuple
        ):
            raise TypeError(f"Expected literal pairs in {name}")
        if len(result.value.elts) != 32:
            raise ValueError(f"Expected 32 tools in {name}")
        for row in result.value.elts:
            # Only the bilingual R7804 has an extra description column.
            tools = row.elts[3 if run == 7804 else 2]
            if not isinstance(tools, ast.Tuple) or len(tools.elts) != 2:
                raise ValueError(f"Expected two implementations in {name}")
            pairs.append(tuple(map(canonicalize, tools.elts)))
    return pairs


def indicators():
    """Flag each R8002 implementation matching either slot of any earlier pair."""
    train, prior = set(), set()
    for run in SOURCES:
        if run == 8002:
            continue
        formulas = {formula for pair in _panel(run) for formula in pair}
        if run == 7822:
            train.update(formulas)
        prior.update(formulas)
    held = _panel(8002)
    return {
        key: np.array([[formula in known for formula in pair] for pair in held])
        for key, known in (("train", train), ("prior", prior))
    }
