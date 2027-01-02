"""R7096. Eight operation pairs sharing one bank of unassigned text inputs."""

import html
import operator
import re
from collections import deque
from datetime import date
from ipaddress import IPv4Address
from pathlib import PurePosixPath
from urllib.parse import quote, quote_plus

import numpy as np

NAMES = (
    ("Format the date as MM/DD/YYYY", "Format the date as DD/MM/YYYY"),
    ("Move the first stop to the end", "Move the last stop to the front"),
    (
        "Write the IPv4 address as hexadecimal bytes in network order",
        "Write the IPv4 address as hexadecimal bytes in reverse order",
    ),
    (
        "Extract the filename including its extension",
        "Extract the filename without its final extension",
    ),
    (
        "Encode the URL component using percent escapes for spaces",
        "Encode the URL component using plus signs for spaces",
    ),
    ("Keep only the letters in the code", "Keep only the digits in the code"),
    (
        "Escape special characters for HTML text",
        "Decode HTML character references into text",
    ),
    (
        "Pad the code on the left with zeros to eight characters",
        "Pad the code on the right with zeros to eight characters",
    ),
)

_VALUES = (
    (
        "2015-07-19",
        "2027-11-02",
        "1998-02-24",
        "2008-03-09",
        "2024-02-29",
        "1995-05-21",
        "2018-08-01",
        "2000-12-31",
        "2011-09-14",
        "2028-01-30",
        "2002-06-03",
        "2021-04-12",
        "2014-10-06",
        "2031-03-26",
        "1989-11-23",
        "2004-07-04",
        "2025-12-08",
        "1997-06-17",
        "2019-02-10",
        "2023-09-05",
    ),
    (
        "York Bath Exeter",
        "Busan Seoul Mokpo Jeju",
        "Bern Basel Zug",
        "Kyoto Osaka Uji Nara Kobe",
        "Oxford Leeds Derby",
        "Reno Mesa Taos Yuma",
        "Graz Linz Vienna",
        "Tours Nice Dijon Lille Metz",
        "Alba Parma Genoa",
        "Porto Lagos Faro Lisbon",
        "Ghent Bruges Leuven",
        "Giza Luxor Aswan Cairo",
        "Lima Cusco Puno",
        "Daegu Suwon Ulsan Andong",
        "Pune Kochi Surat",
        "Hull Ely Dover Luton",
        "Riga Vilnius Tallinn",
        "Split Zadar Zagreb Pula",
        "Tokyo Sendai Akita",
        "Bonn Kiel Hamburg Essen Mainz",
    ),
    (
        "192.0.2.37",
        "10.8.41.92",
        "172.22.5.108",
        "198.51.100.13",
        "203.0.113.55",
        "192.168.26.15",
        "10.54.7.63",
        "172.18.35.211",
        "198.51.100.201",
        "10.17.208.9",
        "192.0.2.144",
        "203.0.113.80",
        "172.31.18.61",
        "192.168.4.156",
        "10.2.12.247",
        "172.16.64.31",
        "192.0.2.71",
        "10.200.91.11",
        "198.51.100.38",
        "203.0.113.249",
    ),
    (
        "docs/plan.txt",
        "out/batch.tar.gz",
        "media/clip.wav",
        "logs/app/debug.log",
        "drafts/leaflet.pdf",
        "shop/daily.sales.csv",
        "frames/rush.jpg",
        "notes/week_24.md",
        "data/scan.bmp",
        "cfg/west.ini",
        "music/waltz.ogg",
        "books/intro.epub",
        "ui/button.svg",
        "demo/lesson.v2.mp4",
        "print/cover.tif",
        "geo/routes.json",
        "prod/card.html",
        "cache/notes.bak",
        "src/lib/build.py",
        "raw/reading.tsv",
    ),
    (
        "elm grove",
        "x+y trial",
        "rail pass/zone",
        "oat & honey",
        "cloud nine",
        "fresh figs",
        "cost per kg",
        "bridge 2 east",
        "mémo bleu",
        "10% cotton",
        "bright red",
        "hot/cold mix",
        "iced tea",
        "table #17",
        "남쪽 문",
        "track one + two",
        "river bend",
        "sky map",
        "fog at noon",
        "hub = main",
    ),
    (
        "MK846",
        "27J5VB",
        "N3F41TX",
        "9YN53",
        "7WA61G",
        "TR7618",
        "551RKT",
        "CV283",
        "PX61Y4",
        "AZ74E",
        "V868U",
        "DZ4301",
        "472HB",
        "PL583",
        "R41Q22",
        "82H7JE",
        "XR619",
        "5AL6M3",
        "W694T",
        "J881GS",
    ),
    (
        "salt & pepper &amp; oil",
        "x < y &lt; z",
        "use &quot;go&quot; > now",
        "b > a &#43; c",
        "tea &amp; cake <3",
        "m &lt; n > r",
        "up & down &#8593;",
        "red & blue &copy;",
        "north > east &gt; west",
        "air & water &#176;C",
        "cold &lt; 5 & wet",
        "hot > 90 &deg;F",
        "p < q &#8800; r",
        "5 & 8 &times; 2",
        "one < two &amp; three",
        "sun & moon &#9733;",
        "pen & ink &reg;",
        "alpha > &beta;",
        "fast & slow &#x2192;",
        "box < 4 &plus; 6",
    ),
    (
        "RQ12",
        "576A",
        "H8",
        "7P3NK",
        "B967",
        "ZN65F3",
        "ED9",
        "X4Q8V1C",
        "92J",
        "C726",
        "M43V9",
        "6UB8",
        "GL5R",
        "E1",
        "FS7C26",
        "Y45K",
        "S934JL",
        "K2W",
        "D61PQ",
        "7V6NX2",
    ),
)


def bank() -> np.ndarray:
    """First four inputs per pair are historical examples. The other sixteen are fresh."""
    return np.asarray(_VALUES, dtype=str)


def _text(x: str) -> str:
    if (
        not isinstance(x, str)
        or not x
        or not x.isprintable()
        or x.strip() != x
        or "`" in x
    ):
        raise ValueError("Expected one nonempty printable text field")
    return str(x)


def execute(g: int, side: int, x: str) -> str:
    """Apply a selected operation to the given input without lookup or external I/O."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(len(NAMES)) or side not in (0, 1):
        raise ValueError("Unknown operation")
    x = _text(x)
    if g == 0:
        result = date.fromisoformat(x).strftime(("%m/%d/%Y", "%d/%m/%Y")[side])
    elif g == 1:
        stops = deque(x.split())
        stops.rotate((-1, 1)[side])
        result = " ".join(stops)
    elif g == 2:
        octets = IPv4Address(x).packed
        result = (octets[::-1] if side else octets).hex()
    elif g == 3:
        path = PurePosixPath(x)
        result = path.stem if side else path.name
    elif g == 4:
        result = (quote, quote_plus)[side](x, safe="")
    elif g == 5:
        result = re.sub(("[^A-Za-z]", "[^0-9]")[side], "", x)
    elif g == 6:
        result = (html.escape, html.unescape)[side](x)
    else:
        result = (str.rjust, str.ljust)[side](x, 8, "0")
    return _text(result)
