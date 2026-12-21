"""R7117. New deterministic paired operations with unassigned literal inputs."""

import base64
import operator
from collections import Counter
from datetime import timedelta
from decimal import Context, Decimal
from email.utils import parseaddr
from fractions import Fraction

import numpy as np

NAMES = (
    (
        "Express the first quantity over the second as a reduced fraction",
        "Express the second quantity over the first as a reduced fraction",
    ),
    (
        "Rotate the character grid clockwise by a quarter turn",
        "Rotate the character grid counterclockwise by a quarter turn",
    ),
    (
        "Replace the first dot in the dotted path with a slash",
        "Replace the last dot in the dotted path with a slash",
    ),
    (
        "Group hexadecimal bytes into pairs from the left with colons",
        "Group hexadecimal bytes into pairs from the right with colons",
    ),
    ("Encode the UTF-8 text as Base64", "Encode the UTF-8 text as Base32"),
    (
        "Read the display name from a mailbox entry",
        "Read the email address from a mailbox entry",
    ),
    (
        "Convert elapsed seconds to hours, minutes and seconds",
        "Convert elapsed seconds to decimal minutes",
    ),
    ("Return the most frequent word", "Return the least frequent word"),
)

_VALUES = (
    (
        "21:33",
        "35:15",
        "34:46",
        "57:42",
        "44:76",
        "93:12",
        "25:65",
        "72:50",
        "119:21",
        "57:69",
        "36:114",
        "91:77",
        "27:75",
        "85:40",
        "63:96",
        "66:39",
        "39:87",
        "95:140",
        "62:36",
        "81:138",
    ),
    (
        "CAT/DOG/OWL",
        "18K/75Q",
        "WAVE/TIDE",
        "402/365/819",
        "P4/V2/K7",
        "6Z8/S23/7NM",
        "FIR/ELM/OAK",
        "BEND/ROAD/EXIT",
        "1974/2036",
        "XZ/UV/PQ",
        "LAP/MUD/RIM",
        "강물/노을/들꽃",
        "MS19/QB72/CV64",
        "ACE/KQT",
        "MINT/ROSE",
        "X8Y/3R4/Z9W",
        "234/891/670",
        "7H/4J/2V/6C",
        "CUP/TIN/BAG",
        "L9F2/A1R8",
    ),
    (
        "piano.keys.ivory",
        "app.views.team.list",
        "forest.oak.leaf",
        "north.hill.station.gate",
        "desk.lamp.shade",
        "music.tempo.track.live",
        "field.late.crop",
        "lake.basin.depth",
        "wiki.art.color.guide",
        "shop.cart.tax.total",
        "sound.level.peak",
        "math.quiz.week3.score",
        "ui.menu.file.open",
        "plants.seeds.tray",
        "train.coach.seat",
        "core.event.time.utc",
        "공연.좌석.구역",
        "survey.district.block.unit",
        "cafe.cake.slice",
        "room.sensor.light.lux",
    ),
    (
        "5D3A94",
        "a5 01 4e c9 28",
        "3B8E061FAD7792",
        "21 fa 8b",
        "973C412564",
        "ef882300ab4c65",
        "4E 18 95 AA 63",
        "cb5237",
        "0B27FC1786D451",
        "72b1ce03986f31a256",
        "F9 35 A8",
        "2a4377ef5b",
        "14de8a6029bf08",
        "63B54C",
        "2e c7 f9 60 1d 4e 75",
        "acf3097266",
        "F650C14D771A23EB80",
        "89fd25",
        "B0716D3C99",
        "2C 15 3E",
    ),
    (
        "apricot pie",
        "metro ticket",
        "시청 앞",
        "picnic",
        "orchid bulbs",
        "Café au lait",
        "harvest 27",
        "faded denim",
        "glass bowl",
        "sunny path",
        "새벽 열차",
        "sea shells",
        "weekend trip",
        "study circle",
        "piñata kit",
        "fern basket",
        "book index",
        "citrus mix",
        "garden hose",
        "loft 42",
    ),
    (
        "Ada Lin <ada@vireo.test>",
        "Kai Moss <km@marsh.example>",
        "Nora Bell <nbell@reef.test>",
        "Luis Paz <luis@kite.example>",
        "Mina Hall <mh@alder.test>",
        "Teo Kim <teo.k@arch.example>",
        "Jade Wu <jwu@plum.test>",
        "Jon Ray <ray@lido.example>",
        "Iris Lane <iris@nova.test>",
        "Max Snow <max.s@coral.example>",
        "Vera Kay <vkay@reed.test>",
        "Niko Park <niko@hall.example>",
        "Remy Chu <rc@pier.test>",
        "Sara Vega <sv@ridge.example>",
        "Omar Fox <omar+work@ruby.test>",
        "Lily Cho <lcho@vista.example>",
        "Milo Hill <milo@vale.test>",
        "Lena Song <ls@dock.example>",
        "Theo Moon <tmoon@cove.test>",
        "Elia Hart <eh@club.example>",
    ),
    (
        "3831",
        "6492",
        "7926",
        "13473",
        "10053",
        "20532",
        "5139",
        "21687",
        "8412",
        "14835",
        "37428",
        "7065",
        "40107",
        "11934",
        "16317",
        "5568",
        "8784",
        "27441",
        "53313",
        "32577",
    ),
    (
        "bead hoop bead ring hoop bead",
        "kiwi lime plum lime kiwi kiwi",
        "길 강 달 강 길 강",
        "oboe horn harp harp horn horn",
        "milk chai milk brew chai milk",
        "fern bud fern fern weed bud",
        "code mode pane mode pane pane",
        "pike eel cod eel eel cod",
        "elm lily fig elm fig fig",
        "dune reef mud reef reef mud",
        "달빛 구름 구름 저녁 달빛 달빛",
        "kite bell tent kite bell kite",
        "nest wing beak wing nest wing",
        "flax hemp sisal hemp hemp flax",
        "lock pin key key key lock",
        "mist snow dew snow mist snow",
        "peach pear apple pear apple apple",
        "sail mast sail sail buoy mast",
        "dock boat raft boat boat raft",
        "flute viola bass viola viola bass",
    ),
)


def bank() -> np.ndarray:
    """Return four historical inputs followed by sixteen new inputs per pair."""
    return np.asarray(_VALUES, dtype=str)


def _field(value):
    if (
        not isinstance(value, str)
        or not value
        or not value.isprintable()
        or value.strip() != value
        or "`" in value
    ):
        raise ValueError("Expected a printable literal on one line")
    return str(value)


def execute(g: int, side: int, x: str) -> str:
    """Run the operation on the supplied literal, without external I/O."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(8) or side not in (0, 1):
        raise ValueError("Unknown operation")
    x = _field(x)
    if g == 0:
        a, b = map(int, x.split(":"))
        if min(a, b) <= 0:
            raise ValueError("Expected two positive quantities")
        result = str(Fraction(b, a) if side else Fraction(a, b))
    elif g == 1:
        rows = x.split("/")
        if not all(rows):
            raise ValueError("Empty grid row")
        if side:
            cols = reversed(list(zip(*rows, strict=True)))
        else:
            cols = zip(*reversed(rows), strict=True)
        result = "/".join("".join(col) for col in cols)
    elif g == 2:
        left, sep, right = (x.partition, x.rpartition)[side](".")
        if not sep:
            raise ValueError("Dotted path required")
        result = left + "/" + right
    elif g == 3:
        result = bytes.fromhex(x).hex(":", (-2, 2)[side])
    elif g == 4:
        encoded = (base64.b64encode, base64.b32encode)[side](x.encode("utf-8"))
        result = encoded.decode("ascii")
    elif g == 5:
        result = parseaddr(x)[side]
    elif g == 6:
        seconds = int(x)
        result = str(
            Context(prec=28).divide(Decimal(seconds), Decimal(60))
            if side
            else timedelta(seconds=seconds)
        )
    else:
        counts = Counter(x.split())
        amount = (max, min)[side](counts.values())
        words = [k for k, n in counts.items() if n == amount]
        if len(words) != 1:
            raise ValueError("Tied word frequencies")
        result = words[0]
    return _field(result)
