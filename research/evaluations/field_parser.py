"""In-memory configuration service with request-local interventions."""

import re
from configparser import ConfigParser, ExtendedInterpolation
from operator import index

import numpy as np


def _position(value, limit):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Expected an integer index")
    i = index(value)
    if not 0 <= i < limit:
        raise ValueError("Index outside the configuration")
    return i


class Service:
    """Each non-root section copies one value from the layer immediately above."""

    __slots__ = ("__layers", "__parser", "__width")

    def __init__(self, parents, names):
        links = np.asarray(parents)
        if links.ndim != 2 or links.dtype.kind not in "iu":
            raise ValueError("Expected a matrix of integer parent indices")
        depth, width = links.shape
        if not 1 <= depth <= 7 or width < 1 or np.any((links < 0) | (links >= width)):
            raise ValueError("Invalid depth, width or parent index")

        sections = np.asarray(names, dtype=object)
        if sections.shape != (depth + 1, width):
            raise ValueError("Each section requires one name, including the root layer")
        if any(
            not isinstance(s, str) or not re.fullmatch("[a-z_][a-z0-9_]*", s)
            for s in sections.flat
        ):
            raise ValueError("Expected lowercase ASCII identifiers")
        if len(set(sections.flat)) != sections.size:
            raise ValueError("Section names must be unique across all layers")

        self.__width = width
        self.__layers = tuple(tuple(layer) for layer in sections)
        parser = ConfigParser(interpolation=ExtendedInterpolation())
        for level, layer in enumerate(self.__layers):
            for col, name in enumerate(layer):
                parser.add_section(name)
                value = "0"
                if level:
                    parent = self.__layers[level - 1][links[level - 1, col]]
                    value = "${" + parent + ":v}"
                parser.set(name, "v", value)
        self.__parser = parser

    def __intervene(self, layer, bits, outputs):
        values = np.asarray(bits)
        if (
            values.shape != (self.__width,)
            or values.dtype.kind not in "biu"
            or np.any((values != 0) & (values != 1))
        ):
            raise ValueError("Expected one binary value per column")
        parser = self.__parser
        names = self.__layers[layer]
        # Preserve the literal references, including at intermediate layers.
        saved = [parser.get(s, "v", raw=True) for s in names]
        try:
            for s, bit in zip(names, values, strict=True):
                parser.set(s, "v", "1" if bit else "0")
            return np.fromiter(
                (int(parser.get(s, "v")) for s in outputs),
                dtype=np.intp,
                count=len(outputs),
            )
        finally:
            for s, value in zip(names, saved, strict=True):
                parser.set(s, "v", value)

    def __child_level(self, level):
        level = _position(level, len(self.__layers))
        if not level:
            raise ValueError("Root sections have no parents")
        return level

    def calibrate(self, level, bits):
        """Set the preceding layer temporarily and read this entire layer."""
        level = self.__child_level(level)
        return self.__intervene(level - 1, bits, self.__layers[level])

    def probe(self, level, child, parent):
        """Activate just one candidate source and read just one dependent."""
        level = self.__child_level(level)
        output = self.__layers[level][_position(child, self.__width)]
        bits = np.zeros(self.__width, dtype=np.intp)
        bits[_position(parent, self.__width)] = 1
        return int(self.__intervene(level - 1, bits, (output,))[0])

    def deliver(self, bits, targets):
        """Inject root inputs and resolve requested (level, column) pairs in order."""
        outputs = tuple(
            self.__layers[_position(i, len(self.__layers))][_position(j, self.__width)]
            for i, j in targets
        )
        return self.__intervene(0, bits, outputs)
