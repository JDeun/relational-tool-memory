"""Paired in-memory library settings for the cause identification trial."""

import json

import numpy as np
import torch
import yaml
from jinja2 import Template
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_version
from pydantic import ConfigDict, TypeAdapter

FAMILIES = ("numpy", "torch", "jinja2", "yaml", "packaging", "pydantic")
DESCRIPTIONS = (
    (
        "Sum down columns rather than across rows",
        "Keep the reduced dimension when finding the maximum",
    ),
    (
        "Sort the numbers in descending order",
        "Use the unbiased estimate of sample variance",
    ),
    (
        "Escape HTML markup in a variable",
        "Keep a trailing newline at the end of a template",
    ),
    ("Sort mapping keys alphabetically", "Write a list in flow style"),
    (
        "Strip trailing zeros when normalizing a version",
        "Include prerelease versions in the allowed set",
    ),
    (
        "Strip surrounding spaces from a string",
        "Convert letters to lowercase during validation",
    ),
)

# Columns are historical, inspection, target and causal experiment inputs.
_INPUTS = (
    (
        (
            "[[2,3,6],[4,7,8]]",
            "[[1,9,2],[5,4,6]]",
            "[[8,7,3],[2,1,4]]",
            "[[7,1,5],[3,9,2]]",
        ),
        ("[[2,8],[4,6]]", "[[1,3],[9,7]]", "[[5,4],[3,2]]", "[[4,7],[8,6]]"),
    ),
    (
        ("[5,1,7]", "[9,4,2]", "[8,3,6]", "[11,3,8]"),
        ("[1,3,5]", "[3,6,9]", "[2,6,10]", "[4,9,14]"),
    ),
    (
        ("<em>peach</em>", "<strong>fig</strong>", "<span>plum</span>", "<b>lime</b>"),
        ("Stock received\n", "Parcel ready\n", "Invoice paid\n", "Order confirmed\n"),
    ),
    (
        (
            '{"width":5,"height":2}',
            '{"size":7,"color":"red"}',
            '{"year":2025,"day":14}',
            '{"weight":4,"length":9}',
        ),
        ('["tea","milk"]', '["mint","lemon"]', '["salt","pepper"]', '["pear","apple"]'),
    ),
    (
        ("1.2.0", "3.0.0", "4.7.0.0", "2.6.0"),
        ('["1.1","1.2rc1"]', '["2.2","2.3b2"]', '["3.0","3.1a1"]', '["2.6","2.7rc2"]'),
    ),
    (
        ("  blue sky ", " fresh pear  ", "  green leaf  ", "  warm bread "),
        ("MORNING", "BlueBird", "Winter Coat", "Copper Bell"),
    ),
)


def _operate(family, axis, mode, text):
    enabled = bool(mode)
    if family == 0:
        matrix = np.asarray(json.loads(text), dtype=np.int64)
        if axis == 0:
            return np.sum(matrix, axis=0 if enabled else 1).tolist()
        return np.max(matrix, axis=1, keepdims=enabled).tolist()

    if family == 1:
        values = torch.tensor(json.loads(text), dtype=torch.float64, device="cpu")
        if axis == 0:
            return torch.sort(values, descending=enabled).values.tolist()
        return torch.var(values, unbiased=enabled).item()

    if family == 2:
        if axis == 0:
            return Template("{{ message }}", autoescape=enabled).render(message=text)
        return Template(text, keep_trailing_newline=enabled).render()

    if family == 3:
        values = json.loads(text)
        if axis == 0:
            return yaml.safe_dump(values, sort_keys=enabled, default_flow_style=False)
        return yaml.safe_dump(values, default_flow_style=enabled)

    if family == 4:
        if axis == 0:
            return canonicalize_version(text, strip_trailing_zero=enabled)
        allowed = SpecifierSet(">=1,<4")
        return list(allowed.filter(json.loads(text), prereleases=enabled))

    config = (
        ConfigDict(str_strip_whitespace=enabled)
        if axis == 0
        else ConfigDict(str_to_lower=enabled)
    )
    return TypeAdapter(str, config=config).validate_python(text)


def call(family: int, axis: int, mode: int, stage: str) -> tuple[str, str]:
    """Return the stage input and serialized result of the selected operation."""
    if family not in range(6) or axis not in (0, 1) or mode not in (0, 1):
        raise ValueError("Invalid tool or setting")
    index = ("past", "probe", "target", "experiment").index(stage)
    text = _INPUTS[family][axis][index]
    result = _operate(family, axis, mode, text)
    return text, json.dumps(result, ensure_ascii=False, separators=(",", ":"))
