"""R7285. Deterministic offline operations on fresh literal requests."""

import operator
import re
from datetime import time
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fnmatch import fnmatchcase
from statistics import mean, median

import numpy as np

NAMES = (
    (
        "Return the fastest route ID from ID:minutes:fare entries",
        "Return the cheapest route ID from ID:minutes:fare entries",
    ),
    (
        "List rolling means of three readings to one decimal place",
        "List rolling medians of three readings to one decimal place",
    ),
    (
        "Add the given minutes to the clock time in HH:MM",
        "Subtract the given minutes from the clock time in HH:MM",
    ),
    (
        "Apply character replacements simultaneously",
        "Apply character replacements in order from left to right",
    ),
    (
        "Find the total surface area of a rectangular box",
        "Find the volume of a rectangular box",
    ),
    (
        "List filenames matching the case-sensitive glob in input order",
        "List filenames not matching the case-sensitive glob in input order",
    ),
    (
        "Follow two outgoing links from the starting station",
        "Follow two incoming links from the starting station",
    ),
    (
        "Return the intersection of two boxes as xmin ymin xmax ymax",
        "Return the enclosing box of both as xmin ymin xmax ymax",
    ),
)

_VALUES = (
    (
        "H89:35:75 B87:63:18 D19:46:30 D34:79:79",
        "M62:72:40 N47:28:54 P34:48:31 G87:62:59",
        "Z81:67:54 Q48:61:70 Q29:57:38 X70:64:14",
        "J68:53:29 B15:43:77 O42:57:35 P59:31:61",
        "K73:30:36 Q91:31:51 J99:50:25 W71:60:31",
        "O15:87:78 I88:34:56 S54:51:55 C79:60:51",
        "C58:64:10 W36:35:24 U69:14:29 G69:42:57",
        "G95:84:40 C10:57:19 S63:23:49 C78:16:79",
        "N42:14:28 U23:61:39 J17:74:31 T68:31:14",
        "Q55:20:41 D15:14:72 J46:31:47 H65:47:58",
        "F44:56:75 K68:50:34 S74:35:37 O99:69:71",
        "T22:78:57 K95:84:40 B86:53:15 J36:41:54",
        "J76:29:61 K51:33:15 S80:55:42 B80:69:56",
        "Q29:74:53 R59:35:63 H77:61:18 N96:83:52",
        "W30:48:31 C99:39:47 L36:38:21 A56:61:18",
        "K16:71:28 B68:56:38 R84:48:57 I11:37:77",
        "S79:19:28 V51:72:35 Q26:23:21 H75:56:61",
        "K72:36:79 W79:13:49 I42:27:60 K11:54:46",
        "F79:83:16 E21:42:77 Z70:39:45 M64:40:24",
        "B65:81:27 A74:89:26 R13:59:41 A52:14:37",
    ),
    (
        "42.7 16.3 39.1 20.8 40.9",
        "18.1 37.3 22.8 45.4 34.8",
        "11.3 21.0 24.4 34.5 13.2",
        "28.8 31.1 38.1 23.4 13.5 25.3 22.1",
        "31.2 45.6 30.4 27.9 42.4",
        "44.5 27.2 39.5 35.5 23.9 18.4",
        "35.1 27.0 19.8 11.9 45.6",
        "40.3 39.4 43.5 28.9 17.5",
        "38.8 22.0 11.7 12.6 29.2 25.2 31.7",
        "17.8 46.7 15.8 38.4 13.4 19.3 12.2",
        "31.2 20.2 12.4 26.5 34.8",
        "23.2 21.9 32.2 27.8 17.4",
        "15.0 20.7 27.6 18.2 36.7 29.2 33.9",
        "23.9 39.8 13.2 24.2 28.0 33.7 46.3",
        "37.2 34.5 14.6 22.1 39.3 38.9",
        "35.7 30.0 33.3 34.4 15.7 24.2",
        "39.9 12.4 33.1 26.9 41.6 23.4",
        "35.9 16.2 27.7 46.6 19.8",
        "38.3 42.1 18.1 29.4 44.6 36.1 37.8",
        "33.8 42.3 32.0 14.9 21.2 43.9 37.3",
    ),
    (
        "02:45 540",
        "14:02 95",
        "15:30 548",
        "05:10 356",
        "23:10 37",
        "09:33 262",
        "10:20 491",
        "16:53 510",
        "06:59 342",
        "18:41 153",
        "02:28 284",
        "22:02 241",
        "12:17 47",
        "08:15 326",
        "02:52 344",
        "05:15 182",
        "14:35 338",
        "17:52 324",
        "17:25 294",
        "06:33 174",
    ),
    (
        "a>b b>c|black rabbit",
        "m>n n>p|summer mist",
        "나>다 다>라|나무 그늘",
        "r>s s>t|rose garden",
        "s>c c>k|school bus",
        "h>w w>q|high hill",
        "i>l l>t|kiwi juice",
        "o>e e>a|open door",
        "파>초 초>노|파랑 초록",
        "k>c c>g|oak leaf",
        "d>b b>v|bird bath",
        "y>u u>i|yellow rose",
        "p>b b>d|paper plane",
        "t>d d>r|tide pool",
        "g>k k>z|king penguin",
        "초>봄 봄>꽃|초록 하늘",
        "n>m m>f|green lake",
        "f>p p>v|flying plane",
        "물>빛 빛>별|물빛 호수",
        "z>x x>j|zebra pen",
    ),
    (
        "17 9 22",
        "2 44 21",
        "2 25 34",
        "15 23 21",
        "11 23 18",
        "30 34 2",
        "45 2 26",
        "13 23 9",
        "7 15 6",
        "23 2 35",
        "10 14 15",
        "37 2 44",
        "35 18 2",
        "8 12 23",
        "26 2 28",
        "12 9 21",
        "15 13 11",
        "2 22 29",
        "23 11 10",
        "2 40 27",
    ),
    (
        "a*.csv aim.csv gum.csv ant.csv oak.csv",
        "???[03].log can1.log bay0.log rim3.log jay5.log",
        "[가나]*.txt 다리.txt 나비.txt 바다.txt 가방.txt",
        "*-v?.svg up-v1.svg le-v3.svg st-a7.svg op-b5.svg",
        "??[56].mp3 cd2.mp3 pg6.mp3 am8.mp3 sm5.mp3",
        "[!wx]*.png wen.png xam.png lip.png bad.png",
        "*z?.dat piz2.dat met1.dat kiz9.dat max3.dat",
        "??b*.wav tub7.wav dan3.wav ham8.wav web4.wav",
        "[ae]*.tar zen.tar eat.tar ash.tar saw.tar",
        "???-?.md pen-4.md box_a.md owl-5.md axe.1.md",
        "[!37]*.mov 31a.mov 85q.mov 74l.mov 50d.mov",
        "??[0-4].zip st6.zip qr2.zip de8.zip wx3.zip",
        "*.jpg ray.jpg gem.jpg tux.svg rat.png",
        "*[동서].pdf 가남.pdf 상서.pdf 하동.pdf 이북.pdf",
        "L??.xml lin.xml Law.xml Lar.xml leg.xml",
        "[bc]?8.* be7.ini cm8.ini bm8.ini cg3.ini",
        "??_[ab].gz xi_a.gz xo_b.gz fu_c.gz ta_d.gz",
        "[!F]*.rtf Fad.rtf Ira.rtf Fun.rtf Lef.rtf",
        "*[ab]?.bmp tot.bmp yap.bmp bed.bmp ebb.bmp",
        "??[!9].m4a zz3.m4a jp9.m4a up9.m4a at5.m4a",
    ),
    (
        "H43 H43>B70 X25>V76 O97>T31 V76>O97 T31>H43 B70>X25",
        "R52 S31>X60 W46>D77 P99>S31 X60>R52 D77>P99 W36>W46 R52>W36",
        "F59 F73>Q46 I22>F59 Q46>A52 M74>I22 A52>U24 U24>M74 F59>F73",
        "V83 J36>G10 S29>J36 H68>G37 M50>V83 G37>S29 V83>H68 G10>M50",
        "F61 G65>E45 E45>G38 G38>L41 V34>N44 F61>V34 N44>G65 L41>F61",
        "H99 Y89>H99 C91>X51 A35>Y89 H99>Y45 Y45>C91 O20>A35 X51>O20",
        "P37 Q30>P37 P37>U51 U51>W10 O17>Q30 T25>S80 S80>O17 W10>T25",
        "U77 U77>P53 B15>J83 P53>Z95 Z95>Q85 Q85>B15 J83>U77",
        "C92 B28>H51 U74>M95 C92>B28 Y96>U74 M95>C92 H51>Y96",
        "T97 H57>Y60 Y60>V71 G55>I57 T97>G55 I57>L88 L88>H57 V71>T97",
        "Z26 Z26>I77 K12>H64 I77>M23 H64>T94 T94>X38 M23>K12 X38>Z26",
        "Z92 Z92>E90 S70>F39 A68>S70 Y36>Z92 E90>Z15 F39>Y36 Z15>A68",
        "U15 U15>B94 B94>M62 M62>S41 S41>M81 M81>U15",
        "M59 M59>I60 I60>Z40 W34>O35 K79>W34 O35>X41 Z40>K79 X41>M59",
        "S18 D52>S18 K69>D52 V91>N46 S18>B19 N46>K69 B19>V91",
        "U22 D60>K60 U22>D60 Y17>U22 K60>Y92 Y92>Y17",
        "W71 B93>W71 A62>W93 W93>V26 V26>R47 R75>B93 R47>R75 W71>A62",
        "A42 V71>F64 B96>G65 G65>V71 F64>P98 P98>A42 B29>B96 A42>B29",
        "J13 S33>J13 H35>K89 K89>Q11 J13>H35 F20>S33 Q11>J81 J81>F20",
        "L27 E80>O31 B24>C20 O31>B24 C20>S60 L27>E80 S60>L27",
    ),
    (
        "11 31 87 58|64 23 69 77",
        "23 21 84 70|18 11 95 90",
        "23 32 95 62|47 11 96 60",
        "30 71 84 75|25 54 74 85",
        "52 27 73 86|10 35 87 66",
        "18 30 32 94|17 16 88 62",
        "21 51 88 65|10 57 41 96",
        "31 52 67 91|41 36 56 82",
        "15 37 78 74|29 53 62 57",
        "12 56 77 96|62 61 79 78",
        "19 34 33 65|11 42 74 86",
        "36 26 40 75|17 21 72 43",
        "19 29 54 94|14 34 30 90",
        "25 58 95 63|23 29 43 69",
        "12 29 51 40|24 37 62 93",
        "70 63 98 76|50 10 97 92",
        "41 26 68 95|14 30 56 39",
        "12 16 59 82|15 28 53 65",
        "42 34 92 40|43 22 54 46",
        "40 49 99 56|16 50 46 61",
    ),
)


def bank() -> np.ndarray:
    """Return four history inputs then sixteen requests per operation pair."""
    return np.asarray(_VALUES, dtype=str)


def _text(x):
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
    """Apply the requested operation to the input itself."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(len(NAMES)) or side not in (0, 1):
        raise ValueError("Unknown operation")
    x = _text(x)

    if g == 0:
        routes = []
        for field in x.split():
            name, minutes, fare = field.split(":")
            if not name or min(int(minutes), int(fare)) < 0:
                raise ValueError("Expected route ID, minutes and fare")
            routes.append((name, int(minutes), int(fare)))
        result = min(routes, key=operator.itemgetter(side + 1))[0]
    elif g == 1:
        with localcontext(Context(prec=50, rounding=ROUND_HALF_EVEN)):
            readings = [
                Decimal(v)
                for v in x.split()
                if re.fullmatch(r"-?[0-9]+(?:[.][0-9]+)?", v)
            ]
            if len(readings) < 3 or len(readings) != len(x.split()):
                raise ValueError("Expected at least three decimal readings")
            windows = zip(readings, readings[1:], readings[2:])
            statistic = median if side else mean
            result = " ".join(format(statistic(w), ".1f") for w in windows)
    elif g == 2:
        clock, minutes = x.split()
        if not re.fullmatch(r"[0-9]{2}:[0-9]{2}", clock) or not minutes.isdecimal():
            raise ValueError("Expected a 24-hour time and nonnegative minutes")
        start = time.fromisoformat(clock)
        offset = -int(minutes) if side else int(minutes)
        total = (60 * start.hour + start.minute + offset) % 1440
        result = time(*divmod(total, 60)).isoformat(timespec="minutes")
    elif g == 3:
        rules, text = x.split("|")
        pairs = {}
        for rule in rules.split():
            source, destination = rule.split(">")
            if len(source) != 1 or len(destination) != 1 or source in pairs:
                raise ValueError("Expected distinct single-character sources")
            pairs[source] = destination
        if not pairs:
            raise ValueError("Expected character substitutions")
        if side:
            result = text
            for source, destination in pairs.items():
                result = result.replace(source, destination)
        else:
            result = text.translate(str.maketrans(pairs))
    elif g == 4:
        a, b, c = map(int, x.split())
        if min(a, b, c) <= 0:
            raise ValueError("Expected three positive edge lengths")
        result = str(a * b * c if side else 2 * (a * b + b * c + c * a))
    elif g == 5:
        pattern, *names = x.split()
        result = " ".join(
            name for name in names if fnmatchcase(name, pattern) != bool(side)
        )
    elif g == 6:
        station, *links = x.split()
        graph = {}
        for link in links:
            start, end = link.split(">")
            if side:
                start, end = end, start
            if not start or not end or start in graph:
                raise ValueError("Expected an unambiguous route")
            graph[start] = end
        try:
            result = graph[graph[station]]
        except KeyError as exc:
            raise ValueError("Expected a two-link route") from exc
    else:
        left, right = x.split("|")
        boxes = []
        for field in (left, right):
            x1, y1, x2, y2 = map(int, field.split())
            if x1 >= x2 or y1 >= y2:
                raise ValueError("Expected increasing box coordinates")
            boxes.append((x1, y1, x2, y2))
        lower, upper = (min, max) if side else (max, min)
        bounds = [
            f(values)
            for f, values in zip((lower, lower, upper, upper), zip(*boxes), strict=True)
        ]
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ValueError("No positive-area intersection")
        result = " ".join(map(str, bounds))
    return _text(result)
