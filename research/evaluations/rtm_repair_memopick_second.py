"""Paired integer calculations with independently specified answers."""


def pairs():
    """Return each pair with history, two probes, a query and answers in input order."""
    return (
        (
            "fishing_port",
            ("Count full fish totes", "Count totes needed for the entire catch"),
            (
                lambda fish, capacity: fish // capacity,
                lambda fish, capacity: (fish + capacity - 1) // capacity,
            ),
            (252, 14),
            (320, 16),
            (281, 12),
            (417, 20),
            (18, 18, 20, 20, 23, 24, 20, 21),
        ),
        (
            "fishing_port",
            ("Weigh the catch without crates", "Find catch weight allowed under quota"),
            (
                lambda landed, tare, quota: landed - tare,
                lambda landed, tare, quota: min(landed - tare, quota),
            ),
            (463, 23, 500),
            (318, 18, 280),
            (246, 21, 225),
            (396, 16, 345),
            (440, 440, 300, 280, 225, 225, 380, 345),
        ),
        (
            "fishing_port",
            (
                "Calculate dockside sale revenue",
                "Calculate market proceeds after freight",
            ),
            (
                lambda kilos, dock, market, haul: kilos * dock,
                lambda kilos, dock, market, haul: kilos * market - haul,
            ),
            (210, 4, 5, 280),
            (375, 3, 6, 400),
            (336, 5, 7, 530),
            (450, 4, 5, 275),
            (840, 770, 1125, 1850, 1680, 1822, 1800, 1975),
        ),
        (
            "fishing_port",
            ("Estimate fuel at the fishing grounds", "Estimate fuel back at port"),
            (
                lambda fuel, hours, burn: fuel - hours * burn,
                lambda fuel, hours, burn: fuel - 2 * hours * burn,
            ),
            (395, 6, 15),
            (280, 5, 21),
            (424, 8, 20),
            (329, 4, 27),
            (305, 215, 175, 70, 264, 104, 221, 113),
        ),
        (
            "bookbinding",
            ("Add blanks to finish a folded sheet", "Add blanks to finish a signature"),
            (
                lambda pages, signature: -pages % 4,
                lambda pages, signature: -pages % signature,
            ),
            (254, 16),
            (357, 16),
            (445, 32),
            (270, 24),
            (2, 2, 3, 11, 3, 3, 2, 18),
        ),
        (
            "bookbinding",
            (
                "Measure the page block in microns",
                "Size the spine in microns up to the next whole millimetre",
            ),
            (
                lambda leaves, thickness: leaves * thickness,
                lambda leaves, thickness: (leaves * thickness + 999) // 1000 * 1000,
            ),
            (260, 100),
            (425, 80),
            (293, 90),
            (330, 105),
            (26000, 26000, 34000, 34000, 26370, 27000, 34650, 35000),
        ),
        (
            "bookbinding",
            ("Count books printable from paper stock", "Count usable book covers"),
            (
                lambda sheets, per_book, covers, flawed: sheets // per_book,
                lambda sheets, per_book, covers, flawed: covers - flawed,
            ),
            (480, 12, 50, 2),
            (344, 8, 47, 5),
            (288, 16, 28, 3),
            (399, 9, 42, 3),
            (40, 48, 43, 42, 18, 25, 44, 39),
        ),
        (
            "bookbinding",
            (
                "Cut thread for separately tied sections",
                "Cut one continuous thread for all sections",
            ),
            (
                lambda height, sections, tail: sections * (height + 2 * tail),
                lambda height, sections, tail: height * sections + 2 * tail,
            ),
            (234, 8, 40),
            (302, 10, 25),
            (219, 12, 30),
            (276, 6, 35),
            (2512, 1952, 3520, 3070, 3348, 2688, 2076, 1726),
        ),
        (
            "dance_studio",
            ("Price all visits as drop-ins", "Find the cheaper of drop-ins and a pass"),
            (
                lambda rate, visits, pass_cost: rate * visits,
                lambda rate, visits, pass_cost: min(rate * visits, pass_cost),
            ),
            (235, 4, 990),
            (355, 3, 1065),
            (298, 6, 1500),
            (410, 8, 3000),
            (940, 940, 1065, 1065, 1788, 1500, 3280, 3000),
        ),
        (
            "dance_studio",
            (
                "Fit back-to-back rehearsals",
                "Fit rehearsals with changeovers between them",
            ),
            (
                lambda minutes, duration, gap: minutes // duration,
                lambda minutes, duration, gap: (minutes + gap) // (duration + gap),
            ),
            (263, 60, 5),
            (305, 50, 8),
            (415, 45, 1),
            (366, 40, 10),
            (4, 4, 6, 5, 9, 9, 9, 7),
        ),
        (
            "dance_studio",
            ("Count complete beats in the track", "Count beats in the choreography"),
            (
                lambda seconds, bpm, phrases, counts: seconds * bpm // 60,
                lambda seconds, bpm, phrases, counts: phrases * counts,
            ),
            (240, 90, 48, 8),
            (304, 120, 68, 8),
            (225, 96, 42, 8),
            (330, 120, 77, 8),
            (360, 384, 608, 544, 360, 336, 660, 616),
        ),
        (
            "dance_studio",
            ("Find the solo dancer capacity", "Find the capacity in dance couples"),
            (
                lambda area, reserved, space: (area - reserved) // space,
                lambda area, reserved, space: (area - reserved) // (2 * space),
            ),
            (380, 48, 8),
            (273, 35, 6),
            (485, 65, 12),
            (342, 42, 7),
            (41, 20, 39, 19, 35, 17, 42, 21),
        ),
        (
            "parcel_lockers",
            (
                "Store parcels in exact-size lockers",
                "Use spare large lockers for small parcels too",
            ),
            (
                lambda small, large, narrow, wide: (
                    min(small, narrow) + min(large, wide)
                ),
                lambda small, large, narrow, wide: min(
                    small + large, narrow + wide, small + wide
                ),
            ),
            (340, 90, 355, 120),
            (293, 80, 258, 110),
            (419, 112, 410, 95),
            (222, 47, 196, 62),
            (430, 430, 338, 368, 505, 505, 243, 258),
        ),
        (
            "parcel_lockers",
            (
                "Reconcile parcels from scan records",
                "Total parcels counted in both locker banks",
            ),
            (
                lambda opening, arrivals, pickups, east, west: (
                    opening + arrivals - pickups
                ),
                lambda opening, arrivals, pickups, east, west: east + west,
            ),
            (312, 45, 36, 192, 129),
            (387, 100, 62, 250, 175),
            (220, 69, 82, 108, 95),
            (460, 54, 76, 310, 120),
            (321, 321, 425, 425, 207, 203, 438, 430),
        ),
        (
            "parcel_lockers",
            (
                "Convert parcel dimensions in millimetres to volumetric grams",
                "Weigh parcel contents without packaging in grams",
            ),
            (
                lambda length, width, height, gross, tare: (
                    length * width * height // 5000
                ),
                lambda length, width, height, gross, tare: gross - tare,
            ),
            (300, 200, 150, 1600, 100),
            (420, 250, 120, 3250, 250),
            (246, 300, 100, 1140, 40),
            (395, 200, 100, 2020, 120),
            (1800, 1500, 2520, 3000, 1476, 1100, 1580, 1900),
        ),
        (
            "parcel_lockers",
            (
                "Look up the locker row from the top",
                "Look up the locker column from the left",
            ),
            (
                lambda number, columns: (number - 1) // columns + 1,
                lambda number, columns: (number - 1) % columns + 1,
            ),
            (364, 14),
            (242, 12),
            (391, 16),
            (469, 18),
            (26, 14, 21, 2, 25, 7, 27, 1),
        ),
        (
            "mosaics",
            (
                "Count checkerboard tiles matching the first tile",
                "Count tiles of the opposite colour",
            ),
            (
                lambda columns, rows: (columns * rows + 1) // 2,
                lambda columns, rows: columns * rows // 2,
            ),
            (294, 17),
            (323, 20),
            (279, 11),
            (409, 13),
            (2499, 2499, 3230, 3230, 1535, 1534, 2659, 2658),
        ),
        (
            "mosaics",
            (
                "Measure the rectangular panel area",
                "Measure a square panel of the same width",
            ),
            (
                lambda width, height: width * height,
                lambda width, height: width * width,
            ),
            (233, 233),
            (340, 294),
            (410, 410),
            (290, 305),
            (54289, 54289, 99960, 115600, 168100, 168100, 88450, 84100),
        ),
        (
            "mosaics",
            ("Count tiles in the outer border", "Count tiles inside the border"),
            (
                lambda columns, rows: 2 * (columns + rows) - 4,
                lambda columns, rows: (columns - 2) * (rows - 2),
            ),
            (301, 3),
            (258, 7),
            (406, 6),
            (470, 5),
            (604, 299, 526, 1280, 820, 1616, 946, 1404),
        ),
        (
            "mosaics",
            (
                "Price tiles and spares at retail",
                "Apply the trade discount to the tile order",
            ),
            (
                lambda tiles, spares, price, discount: (tiles + spares) * price,
                lambda tiles, spares, price, discount: (
                    (tiles + spares) * price * (100 - discount) // 100
                ),
            ),
            (206, 14, 5, 10),
            (372, 28, 2, 15),
            (452, 8, 3, 20),
            (231, 19, 4, 25),
            (1100, 990, 800, 680, 1380, 1104, 1000, 750),
        ),
        (
            "water_park",
            (
                "Count riders left over after forming full groups",
                "Count riders waiting after one fleet launch",
            ),
            (
                lambda riders, seats, rafts: riders % seats,
                lambda riders, seats, rafts: max(0, riders - seats * rafts),
            ),
            (315, 6, 52),
            (370, 8, 40),
            (402, 5, 80),
            (263, 4, 61),
            (3, 3, 2, 50, 2, 2, 3, 19),
        ),
        (
            "water_park",
            (
                "Allow whole minutes to fill with the main pump",
                "Allow whole minutes to fill with the backup pump",
            ),
            (
                lambda volume, main, backup: (volume + main - 1) // main,
                lambda volume, main, backup: (volume + backup - 1) // backup,
            ),
            (388, 35, 34),
            (220, 42, 41),
            (312, 40, 34),
            (479, 52, 61),
            (12, 12, 6, 6, 8, 10, 10, 8),
        ),
        (
            "water_park",
            (
                "Count lifeguards by swimmer load",
                "Count lifeguards by pool assignments",
            ),
            (
                lambda swimmers, ratio, pools, per_pool: (
                    (swimmers + ratio - 1) // ratio
                ),
                lambda swimmers, ratio, pools, per_pool: pools * per_pool,
            ),
            (423, 50, 4, 2),
            (238, 35, 5, 2),
            (278, 40, 3, 2),
            (351, 50, 5, 2),
            (9, 8, 7, 10, 7, 6, 8, 10),
        ),
        (
            "water_park",
            (
                "Count seconds of active waves",
                "Count seconds of calm water between waves",
            ),
            (
                lambda seconds, wave, calm: (
                    wave * (seconds // (wave + calm))
                    + min(seconds % (wave + calm), wave)
                ),
                lambda seconds, wave, calm: (
                    calm * (seconds // (wave + calm))
                    + max(0, seconds % (wave + calm) - wave)
                ),
            ),
            (386, 45, 15),
            (275, 30, 20),
            (453, 48, 12),
            (321, 25, 15),
            (296, 90, 175, 100, 369, 84, 201, 120),
        ),
        (
            "cinema_projection",
            ("Count full seconds of film", "Round film duration to the nearest second"),
            (
                lambda frames, fps: frames // fps,
                lambda frames, fps: (2 * frames + fps) // (2 * fps),
            ),
            (250, 24),
            (325, 25),
            (427, 24),
            (289, 30),
            (10, 10, 13, 13, 17, 18, 9, 10),
        ),
        (
            "cinema_projection",
            (
                "Total feature and trailer minutes",
                "Include breaks between feature reels",
            ),
            (
                lambda feature, trailers, reels, gap: feature + trailers,
                lambda feature, trailers, reels, gap: (
                    feature + trailers + (reels - 1) * gap
                ),
            ),
            (214, 12, 1, 8),
            (268, 15, 3, 10),
            (229, 9, 1, 9),
            (313, 10, 4, 8),
            (226, 226, 283, 303, 238, 238, 323, 347),
        ),
        (
            "cinema_projection",
            (
                "Find image width from lens throw ratio",
                "Find widescreen width at the given height",
            ),
            (
                lambda distance, throw, span, height: distance * span // throw,
                lambda distance, throw, span, height: height * 16 // 9,
            ),
            (405, 3, 2, 162),
            (372, 2, 1, 99),
            (264, 5, 4, 126),
            (438, 3, 2, 153),
            (270, 288, 186, 176, 211, 224, 292, 272),
        ),
        (
            "cinema_projection",
            (
                "Find remaining rated lamp hours",
                "Find usable lamp hours after setting a reserve",
            ),
            (
                lambda used, lifetime, reserve: lifetime - used,
                lambda used, lifetime, reserve: lifetime - used - reserve,
            ),
            (320, 1200, 50),
            (427, 1500, 100),
            (367, 1000, 75),
            (484, 2000, 125),
            (880, 830, 1073, 973, 633, 558, 1516, 1391),
        ),
        (
            "audio_recording",
            ("Count audio frames per take", "Count sample values across all channels"),
            (
                lambda seconds, rate, channels: seconds * rate,
                lambda seconds, rate, channels: seconds * rate * channels,
            ),
            (216, 44100, 1),
            (302, 48000, 2),
            (374, 32000, 1),
            (467, 48000, 4),
            (
                9525600,
                9525600,
                14496000,
                28992000,
                11968000,
                11968000,
                22416000,
                89664000,
            ),
        ),
        (
            "audio_recording",
            ("Bill each quarter hour started", "Bill each full hour started"),
            (
                lambda minutes, quarter_rate: (minutes + 14) // 15 * quarter_rate,
                lambda minutes, quarter_rate: (minutes + 59) // 60 * quarter_rate * 4,
            ),
            (230, 25),
            (414, 20),
            (267, 30),
            (382, 18),
            (400, 400, 560, 560, 540, 600, 468, 504),
        ),
        (
            "audio_recording",
            (
                "Find the take length after trimming",
                "Find the repeated backing loop length",
            ),
            (
                lambda seconds, head, tail, loop, repeats: seconds - head - tail,
                lambda seconds, head, tail, loop, repeats: loop * repeats,
            ),
            (365, 5, 12, 30, 11),
            (405, 13, 7, 50, 8),
            (276, 8, 15, 21, 12),
            (228, 7, 11, 32, 7),
            (348, 330, 385, 400, 253, 252, 210, 224),
        ),
        (
            "audio_recording",
            (
                "Find the louder channel peak",
                "Measure the difference between channel peaks",
            ),
            (
                lambda left, right: max(left, right),
                lambda left, right: abs(left - right),
            ),
            (385, 423),
            (255, 174),
            (346, 351),
            (477, 324),
            (423, 38, 255, 81, 351, 5, 477, 153),
        ),
    )
