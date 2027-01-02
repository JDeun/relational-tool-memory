"""In-memory paired settings for six library families with fixed inputs."""

import json

import attrs
import click
import networkx as nx
import sympy
from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters.html import HtmlFormatter
from pygments.lexers.python import PythonLexer

FAMILIES = ("networkx", "markdown_it", "click", "attrs", "pygments", "sympy")
DESCRIPTIONS = (
    (
        "Use edge weights to measure shortest paths",
        "Count only incoming edges when measuring degree",
    ),
    (
        "Allow raw HTML in rendered text",
        "Turn ordinary line breaks into hard breaks",
    ),
    (
        "Ignore letter case when matching choices",
        "Clamp out-of-range integers to the nearest boundary",
    ),
    (
        "Show the field in the object representation",
        "Use the field when comparing objects for equality",
    ),
    (
        "Display line numbers alongside highlighted text",
        "Use inline styles instead of CSS classes",
    ),
    (
        "Expand products into polynomial terms",
        "Evaluate the derivative before returning it",
    ),
)

# Each row holds the past, probe, target and causal experiment inputs.
_INPUTS = (
    (
        (
            "[[0,1,8],[0,2,2],[2,1,3]]",
            "[[0,2,3],[2,1,4],[0,3,5],[3,1,6]]",
            "[[0,1,12],[0,2,2],[2,3,3],[3,1,4]]",
            "[[0,2,4],[2,3,6],[3,1,1]]",
        ),
        (
            "[[1,0],[0,2]]",
            "[[1,0],[2,0],[0,3]]",
            "[[0,1],[0,2],[0,3]]",
            "[[1,0],[2,0],[3,0],[0,4],[0,5]]",
        ),
    ),
    (
        ("A <b>pear</b>", "An <em>oak</em>", "The <i>lake</i>", "A <u>kite</u>"),
        ("mint\ntea", "north\nwind", "river\nbank", "soft\nrain"),
    ),
    (
        ("AMBER", "Cobalt", "JaDe", "RuBy"),
        ("-3", "18", "-7", "24"),
    ),
    (
        ('["pear","fresh"]', '["boat","blue"]', '["map","folded"]', '["tea","hot"]'),
        (
            '["lamp","red","green"]',
            '["chair","oak","pine"]',
            '["cup","small","large"]',
            '["coat","linen","wool"]',
        ),
    ),
    (
        (
            "height = 8\nwidth = 3",
            "stock = 4\nboxes = 7",
            "cost = 9\ntax = 2",
            "day = 5\nmonth = 6",
        ),
        ("ready = True", "status = None", "empty = False", "route = 'east'"),
    ),
    (
        ("[2,3]", "[4,5]", "[1,7]", "[3,6]"),
        ("[2,4,3]", "[3,5,7]", "[5,3,4]", "[7,2,8]"),
    ),
)


def _operate(family, axis, enabled, text):
    if family == 0:
        graph = nx.DiGraph()
        if axis == 0:
            graph.add_weighted_edges_from(json.loads(text))
            return nx.shortest_path_length(
                graph, 0, 1, weight="weight" if enabled else None
            )
        graph.add_edges_from(json.loads(text))
        return graph.in_degree(0) if enabled else graph.degree(0)

    if family == 1:
        flag = "html" if axis == 0 else "breaks"
        return MarkdownIt("commonmark", {flag: enabled}).render(text)

    if family == 2:
        if axis == 0:
            converter = click.Choice(
                ("amber", "cobalt", "jade", "ruby"), case_sensitive=not enabled
            )
        else:
            converter = click.IntRange(0, 10, clamp=enabled)
        try:
            return converter.convert(text, None, None)
        except click.BadParameter as exc:
            return type(exc).__name__

    if family == 3:

        @attrs.define
        class Record:
            name: str
            note: str = attrs.field(repr=axis != 0 or enabled, eq=axis != 1 or enabled)

        values = json.loads(text)
        if axis == 0:
            return repr(Record(*values))
        name, left, right = values
        return Record(name, left) == Record(name, right)

    if family == 4:
        formatter = HtmlFormatter(
            linenos=axis == 0 and enabled, noclasses=axis == 1 and enabled
        )
        return highlight(text, PythonLexer(), formatter)

    x = sympy.Symbol("x")
    if axis == 0:
        a, b = json.loads(text)
        product = (x + a) * (x + b)
        return str(sympy.expand(product) if enabled else product)
    coefficient, power, slope = json.loads(text)
    polynomial = coefficient * x**power + slope * x
    return str(sympy.Derivative(polynomial, x, evaluate=enabled))


def call(family: int, axis: int, mode: int, stage: str) -> tuple[str, str]:
    """Return a fixed request and the serialized library response."""
    if family not in range(6) or axis not in (0, 1) or mode not in (0, 1):
        raise ValueError("Invalid tool or setting")
    index = ("past", "probe", "target", "experiment").index(stage)
    text = _INPUTS[family][axis][index]
    result = _operate(family, axis, bool(mode), text)
    return text, json.dumps(result, ensure_ascii=False, separators=(",", ":"))
