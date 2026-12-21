"""R7300. Offline tool pairs with equal-length alternatives on all frozen inputs."""

import operator
import re
from itertools import pairwise

import numpy as np

NAMES = (
    (
        "Reflect point x y in the vertical line through u v (u v|x y)",
        "Reflect point x y in the horizontal line through u v (u v|x y)",
    ),
    (
        "Find the sample ID ending the largest rise in consecutive ID:value readings",
        "Find the sample ID ending the largest fall in consecutive ID:value readings",
    ),
    (
        "Gather letters by the given one-based positions (positions|letters)",
        "Put letters at the given one-based positions (positions|letters)",
    ),
    (
        "Blend hex RGB colors with first:second weights 2:1, rounding each byte",
        "Blend hex RGB colors with first:second weights 1:2, rounding each byte",
    ),
    (
        "Find the highest-sales interval HH-HH, end excluded (start hour, width, hourly sales)",
        "Find the lowest-sales interval HH-HH, end excluded (start hour, width, hourly sales)",
    ),
    (
        "Replace each compass step with its opposite in the same order",
        "Write the return trip by undoing the compass steps in reverse order",
    ),
    (
        "Read tree labels in left-root-right order from root(left,right) notation",
        "Read tree labels in left-right-root order from root(left,right) notation",
    ),
    (
        "Pay after the percent discount, rounding the discount down (cents percent fixed_cents)",
        "Pay after the fixed discount (cents percent fixed_cents)",
    ),
)

_VALUES = (
    (
        "62 56|65 55",
        "48 50|37 44",
        "38 75|50 78",
        "72 41|69 51",
        "76 65|84 64",
        "83 51|76 50",
        "45 54|55 61",
        "32 73|26 74",
        "80 76|89 63",
        "30 46|17 35",
        "44 54|50 68",
        "81 64|71 78",
        "60 50|71 48",
        "45 53|35 40",
        "49 28|62 31",
        "83 48|82 52",
        "34 50|49 49",
        "79 39|70 24",
        "61 58|64 66",
        "43 80|37 85",
    ),
    (
        "D53:423 W90:740 B24:999 E87:181 Q63:332 S39:554",
        "W10:585 T64:564 L55:865 C41:772 O15:244 B23:275",
        "I57:872 D18:581 Q89:770 F26:967 X82:860 P76:227",
        "E81:703 N71:425 S79:472 U80:470 P79:701 H75:431",
        "Q96:426 T41:484 B51:317 D79:206 V13:415 O85:949",
        "E50:114 Y37:970 K92:988 B94:618 S91:853 I21:921",
        "F44:404 S33:490 O59:847 M62:587 E99:257 N93:304",
        "C63:564 U76:298 S95:236 K64:901 L14:995 V22:586",
        "R96:914 C86:170 W50:205 N30:343 P19:884 Y22:602",
        "I22:579 Z14:786 O92:647 H59:556 X12:607 G94:870",
        "Z75:407 F35:993 V90:751 J19:186 W96:415 Y70:312",
        "U11:624 M26:165 G57:999 C94:894 Y38:362 P19:841",
        "Y10:170 S92:533 W89:434 X30:866 T88:972 R26:655",
        "O28:851 Z91:490 C91:551 A25:471 D41:709 V49:877",
        "V95:509 Z72:639 M78:439 X47:253 Y14:485 C83:878",
        "D67:154 L82:593 F96:982 Z98:741 G52:785 X82:552",
        "O34:435 T63:245 P98:602 X21:627 E37:243 K90:564",
        "R81:382 E86:168 W48:308 Q51:955 K19:753 G74:269",
        "O87:623 D90:452 N71:474 T60:366 R15:741 Z29:597",
        "C16:686 G26:589 Y58:249 H66:394 O63:129 I52:747",
    ),
    (
        "26715483|LZMPDGYW",
        "2367415|UCNIWVA",
        "4617352|EXFJBKI",
        "164325|BQONXV",
        "536879124|QDCKFXYOR",
        "15724368|YEBXLKHU",
        "153246|UFKNEX",
        "76341825|UMHIRWVO",
        "637145829|TQBOYZECJ",
        "7251364|FVXDATI",
        "376148529|HAJMZRDFN",
        "17234685|PCZDXLFT",
        "136425|YVSPRC",
        "316487259|PMZJLIBSV",
        "352641|FLJPUK",
        "538746912|WRTNOSEZC",
        "362541|QKDMWL",
        "4375126|PIRXKGC",
        "546321|MXVZEC",
        "653214|EOMBCT",
    ),
    (
        "D40BDF 7F2B37",
        "C601D9 C79CFB",
        "2174AB D873CB",
        "FF1C8F CBBEF7",
        "ABC34F 42B0DC",
        "3960DC 9639D2",
        "DF28E0 EFB19F",
        "7F6A2B 084B53",
        "09A800 E21624",
        "BA134A 697DE9",
        "905523 E4234D",
        "A814AE BF8A06",
        "65E366 684E84",
        "474C1D 150CAC",
        "3E56A6 BC9809",
        "88E1BF 4E34FC",
        "6D162E 7B3527",
        "8DC331 6CFBC3",
        "8A1DA5 463B32",
        "D58E4D AAC81E",
    ),
    (
        "17 2 45 69 68 96 51 75 30 91 36 25",
        "4 3 60 47 30 63 61 15 64 39 16 86",
        "19 4 94 45 13 93 71 38 74 73 89 41",
        "4 5 65 35 30 82 26 61 54 59 85 99",
        "17 6 54 67 46 57 15 25 90 81 17 10",
        "22 2 42 96 37 88 19 82 23 45 17 54",
        "5 3 51 95 12 36 78 68 17 44 85 52",
        "22 4 43 14 98 42 72 33 61 99 16 59",
        "17 5 90 57 56 23 35 78 63 46 15 22",
        "23 6 91 95 64 26 61 18 37 90 56 73",
        "1 2 38 60 75 33 16 83 79 89 22 94",
        "20 3 35 47 62 14 65 79 22 45 84 96",
        "10 4 48 50 25 61 35 76 27 26 10 79",
        "21 5 99 65 86 96 64 40 52 29 13 79",
        "11 6 78 18 25 74 26 37 44 79 19 59",
        "15 2 13 15 30 93 18 28 51 94 50 39",
        "7 3 90 81 46 75 99 67 97 94 38 20",
        "9 4 80 55 58 35 71 48 77 12 42 59",
        "23 5 27 32 81 30 51 64 65 85 46 77",
        "3 6 35 12 34 45 74 97 80 13 32 79",
    ),
    (
        "ESESSWWSN",
        "WWEWESEEWN",
        "WNESWSNWSEWNEW",
        "SWSWNWSSWSW",
        "NNSNWNSNEW",
        "NEWNNESEEE",
        "SEEWSWENWWW",
        "EEWEWNESNNSNN",
        "NEEWWNSW",
        "WSSEENESESS",
        "NWEENSNNESEN",
        "ENESESNE",
        "WNSESSNSNSSS",
        "SENSWEEEWS",
        "EEESNSNSWNEWNE",
        "EEEESNESNWN",
        "WWNEEWEEWSNNE",
        "SNESSENENN",
        "WWWWWWWE",
        "WWEESSSSSENWS",
    ),
    (
        "E(T(X(H,C),L),O)",
        "E(Y(J(T,L),N(R,X)),C)",
        "G(N,Z(S(O(V,D),C(Y,L)),U))",
        "D(R(B,K),W(N,G))",
        "W(G(E(H,F),T(S,I)),C)",
        "I(T(J(K,P),N(C,Q)),U(B,L))",
        "A(H(L,S(C,E)),Y)",
        "P(Z(C,W(J,B)),L(Q,U))",
        "F(R(Y,J),T(I(H,U),B(E,C)))",
        "Q(R(J,D),X(Z,W))",
        "I(S(L,M(N(Y,C),T)),A)",
        "U(I,W(Q,Y(X(H,A),N(T,K))))",
        "B(S,V(Y(O,E),A))",
        "E(W,C(J,B(Q(G,D),H)))",
        "V(D(G,T(H(F(S,J),N),I)),E)",
        "C(E(K,V(B,G)),H)",
        "T(U(J,Y(S,P(L,I))),G)",
        "X(B,Y(I(U(J,K(T,V)),A),H))",
        "B(M(A(S,F),K),X)",
        "D(Q,P(J(F,H),T(E,V)))",
    ),
    (
        "83383 21 18649",
        "23180 26 4399",
        "43272 20 7227",
        "65167 32 22834",
        "99840 5 4072",
        "57256 39 24244",
        "53649 13 5560",
        "87495 41 37347",
        "69293 10 5952",
        "75696 16 12908",
        "62758 30 19685",
        "33584 31 8566",
        "92562 17 14883",
        "93993 24 21384",
        "96136 19 19069",
        "80432 15 11050",
        "73348 10 8006",
        "33222 5 3249",
        "76227 8 6113",
        "68198 13 8644",
    ),
)


def bank() -> np.ndarray:
    """The first four inputs are for the archive and the other sixteen for requests."""
    return np.asarray(_VALUES, dtype=str)


def _tree(text, side):
    chars = iter(text)

    def subtree():
        root = next(chars, "")
        if not root.isalpha():
            raise ValueError("Expected a one-letter node")
        sep = next(chars, "")
        if sep != "(":
            return root, sep
        left, comma = subtree()
        right, close = subtree()
        if (comma, close) != (",", ")"):
            raise ValueError("Expected two complete subtrees")
        result = left + right + root if side else left + root + right
        return result, next(chars, "")

    result, end = subtree()
    if end:
        raise ValueError("Characters after tree")
    return result


def execute(g: int, side: int, x: str) -> str:
    """Run the requested function, including on inputs outside the frozen bank."""
    g, side = operator.index(g), operator.index(side)
    if g not in range(len(NAMES)) or side not in (0, 1):
        raise ValueError("Unknown operation")
    if (
        not isinstance(x, str)
        or not x
        or x.strip() != x
        or not x.isprintable()
        or "`" in x
    ):
        raise ValueError("Expected printable nonempty text")
    x = str(x)
    if g == 0:
        pivot, point = x.split("|")
        u, v = map(int, pivot.split())
        a, b = map(int, point.split())
        return f"{a} {2 * v - b}" if side else f"{2 * u - a} {b}"
    if g == 1:
        ids = []
        readings = []
        for field in x.split():
            name, value = field.split(":")
            if not name or name in ids:
                raise ValueError("Expected distinct sample identifiers")
            ids.append(name)
            readings.append(int(value))
        changes = [b - a for a, b in pairwise(readings)]
        if not changes or min(changes) >= 0 or max(changes) <= 0:
            raise ValueError("Expected a rise and a fall")
        value = (min if side else max)(changes)
        if changes.count(value) != 1:
            raise ValueError("No unique extremum")
        return ids[1 + changes.index(value)]
    if g == 2:
        digits, text = x.split("|")
        positions = [int(d) - 1 for d in digits]
        if not text.isalpha() or sorted(positions) != list(range(len(text))):
            raise ValueError("Expected a permutation of one-based letter positions")
        if side:
            out = [""] * len(text)
            for c, i in zip(text, positions, strict=True):
                out[i] = c
            return "".join(out)
        return "".join(text[i] for i in positions)
    if g == 3:
        left, right = x.split()
        if not all(re.fullmatch("[A-Fa-f0-9]{6}", c) for c in (left, right)):
            raise ValueError("Expected two RGB triplets")
        if side:
            left, right = right, left
        return "".join(
            f"{(2 * a + b + 1) // 3:02X}"
            for a, b in zip(bytes.fromhex(left), bytes.fromhex(right), strict=True)
        )
    if g == 4:
        start, width, *sales = map(int, x.split())
        if not 0 <= start < 24 or not 1 <= width < len(sales) <= 24 or min(sales) < 0:
            raise ValueError("Expected start hour, window width and nonnegative sales")
        totals = [sum(sales[i : i + width]) for i in range(len(sales) - width + 1)]
        value = (min if side else max)(totals)
        if totals.count(value) != 1:
            raise ValueError("No unique interval")
        first = start + totals.index(value)
        return f"{first % 24:02d}-{(first + width) % 24:02d}"
    if g == 5:
        if set(x) - set("NESW"):
            raise ValueError("Expected cardinal compass steps")
        opposite = x.translate(str.maketrans("NESW", "SWNE"))
        return opposite[::-1] if side else opposite
    if g == 6:
        return _tree(x, side)
    cents, percent, fixed = map(int, x.split())
    if not 0 <= percent <= 100 or not 0 <= fixed <= cents:
        raise ValueError("Invalid amount or discount")
    return str(cents - (fixed if side else cents * percent // 100))
