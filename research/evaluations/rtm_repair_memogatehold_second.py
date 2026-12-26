"""Paired arithmetic procedures for eight additional fields in R7981."""

FIELDS = (
    "enameling",
    "woodturning",
    "sushi preparation",
    "fruit preserves",
    "picture framing",
    "leather tooling",
    "coffee roasting",
    "dioramas",
)


def pairs():
    """Return tool names, descriptions, implementations, inputs and paired outputs."""
    return (
        # Enameling
        (
            "enamel_pin_powder",
            (
                "Add one touch-up reserve when the enamel pin count reaches the batch limit.",
                "Allow one extra gram of powder per pin.",
            ),
            (
                lambda pins, coat, limit, touchup: (
                    pins * coat + (touchup if pins >= limit else 0)
                ),
                lambda pins, coat, limit, touchup: pins * (coat + 1),
            ),
            (61, 7, 35, 61),
            (23, 2, 23, 27),
            (32, 2, 42, 58),
            (488, 488, 73, 69, 64, 96),
        ),
        (
            "enamel_tile_racks",
            (
                "Count full or partial firing racks including spare tiles.",
                "Set aside one row per rack for test pieces and fire only the ordered tiles.",
            ),
            (
                lambda tiles, columns, rows, spares: (
                    (tiles + spares + columns * rows - 1) // (columns * rows)
                ),
                lambda tiles, columns, rows, spares: (
                    (tiles + columns * (rows - 1) - 1) // (columns * (rows - 1))
                ),
            ),
            (78, 5, 6, 2),
            (38, 6, 8, 1),
            (91, 3, 5, 6),
            (3, 4, 1, 1, 7, 8),
        ),
        (
            "enamel_border_area",
            (
                "Enamel the border just inside a square blank.",
                "Add a square enamel surround outside the blank, including the four outer corners.",
            ),
            (
                lambda side, rim, margin: side * side - (side - 2 * rim) ** 2,
                lambda side, rim, margin: 4 * margin * (side + margin),
            ),
            (61, 3, 3),
            (62, 3, 2),
            (39, 5, 3),
            (696, 768, 708, 512, 680, 504),
        ),
        (
            "enamel_clasp_order",
            (
                "Fit one clasp per pin plus a second for each jumbo pin and buy whole packets.",
                "Fit two clasps on each pin except pieces already fitted.",
            ),
            (
                lambda pins, jumbo, packet, credit: (
                    ((pins + jumbo + packet - 1) // packet) * packet
                ),
                lambda pins, jumbo, packet, credit: 2 * (pins - credit),
            ),
            (22, 10, 7, 11),
            (42, 4, 21, 4),
            (27, 9, 24, 10),
            (35, 22, 63, 76, 48, 34),
        ),
        # Woodturning
        (
            "turning_bowl_blanks",
            (
                "Reject both ends of a turning block and divide the usable middle into equal blanks.",
                "Drop one end only and sacrifice a waste block on every blank.",
            ),
            (
                lambda timber, trim, height, waste: (timber - 2 * trim) // height,
                lambda timber, trim, height, waste: (timber - trim) // (height + waste),
            ),
            (295, 12, 57, 5),
            (447, 12, 49, 7),
            (219, 24, 58, 7),
            (4, 4, 8, 7, 2, 3),
        ),
        (
            "lathe_shop_charge",
            (
                "Cut the hourly rate on orders of at least sixteen pieces.",
                "Bill a single setup charge and reduce each hourly rate by one unit.",
            ),
            (
                lambda pieces, hours, rate, base, discount: (
                    pieces * hours * (rate - discount if pieces >= 16 else rate)
                ),
                lambda pieces, hours, rate, base, discount: (
                    base + pieces * hours * (rate - 1)
                ),
            ),
            (22, 7, 8, 20, 5),
            (10, 3, 8, 30, 3),
            (13, 8, 8, 31, 1),
            (462, 1098, 240, 240, 832, 759),
        ),
        (
            "turned_spindle_length",
            (
                "Measure the spindle including both tenons with one shoulder recess.",
                "Use a plain shaft with matching extension collars.",
            ),
            (
                lambda shaft, tenon, shoulder, collar: shaft + 2 * tenon - shoulder,
                lambda shaft, tenon, shoulder, collar: shaft + 2 * collar,
            ),
            (282, 14, 25, 24),
            (293, 42, 37, 16),
            (156, 12, 39, 7),
            (285, 330, 340, 325, 141, 170),
        ),
        (
            "turning_disc_packs",
            (
                "Buy a separate pack supply for each abrasive grade.",
                "Buy mixed-grade discs but discard each disc one bowl earlier.",
            ),
            (
                lambda bowls, grades, life, pack: (
                    grades * ((bowls + life * pack - 1) // (life * pack))
                ),
                lambda bowls, grades, life, pack: (
                    (bowls * grades + (life - 1) * pack - 1) // ((life - 1) * pack)
                ),
            ),
            (72, 3, 12, 5),
            (59, 6, 8, 7),
            (39, 3, 10, 7),
            (6, 4, 12, 8, 3, 2),
        ),
        # Sushi preparation
        (
            "sushi_nori_sheets",
            (
                "Use whole sheets on thick rolls, half sheets on slim rolls and keep a spare supply.",
                "Use a full sheet per roll and add sheets for hand wraps.",
            ),
            (
                lambda thick, slim, reserve, wraps: thick + (slim + 1) // 2 + reserve,
                lambda thick, slim, reserve, wraps: thick + slim + wraps,
            ),
            (17, 7, 8, 5),
            (16, 16, 7, 5),
            (7, 5, 4, 3),
            (29, 29, 31, 37, 14, 15),
        ),
        (
            "sushi_rice_grams",
            (
                "Set aside a single sample after portioning rice for each piece.",
                "Add the same overfill allowance to every plate.",
            ),
            (
                lambda plates, pieces, portion, sample, extra: (
                    plates * pieces * portion + sample
                ),
                lambda plates, pieces, portion, sample, extra: (
                    plates * (pieces * portion + extra)
                ),
            ),
            (22, 4, 29, 24, 4),
            (24, 4, 22, 48, 2),
            (8, 7, 11, 66, 5),
            (2576, 2640, 2160, 2160, 682, 656),
        ),
        (
            "sushi_tray_count",
            (
                "Pack complete trays using all slices.",
                "Keep test slices from every roll and reserve three cells per tray for garnishes.",
            ),
            (
                lambda rolls, slices, cells, testers: rolls * slices // cells,
                lambda rolls, slices, cells, testers: (
                    rolls * (slices - testers) // (cells - 3)
                ),
            ),
            (37, 5, 10, 2),
            (26, 8, 10, 1),
            (36, 7, 13, 3),
            (18, 15, 20, 26, 19, 14),
        ),
        (
            "sushi_condiment_cups",
            (
                "Send one cup per plate and add individual cups when the guest count reaches the party threshold.",
                "Give every guest two cups and provide a fixed set of spares.",
            ),
            (
                lambda plates, diners, party, spare: (
                    plates if diners < party else plates + diners
                ),
                lambda plates, diners, party, spare: 2 * diners + spare,
            ),
            (35, 17, 15, 10),
            (7, 21, 11, 3),
            (24, 12, 17, 2),
            (52, 44, 28, 45, 24, 26),
        ),
        # Fruit preserves
        (
            "preserve_jar_yield",
            (
                "Count full jars after subtracting a single cooking loss.",
                "Fill larger jars that each take twenty-one additional grams, assuming no loss.",
            ),
            (
                lambda pulp, sugar, capacity, loss: (pulp + sugar - loss) // capacity,
                lambda pulp, sugar, capacity, loss: (pulp + sugar) // (capacity + 21),
            ),
            (1266, 576, 407, 129),
            (3045, 185, 334, 252),
            (1146, 390, 235, 243),
            (4, 4, 8, 9, 5, 6),
        ),
        (
            "preserve_label_sheets",
            (
                "Include proof labels and share sheets across all cases.",
                "Start each case on a fresh sheet with no proof labels.",
            ),
            (
                lambda cases, jars, labels, proofs: (
                    (cases * jars + proofs + labels - 1) // labels
                ),
                lambda cases, jars, labels, proofs: (
                    cases * ((jars + labels - 1) // labels)
                ),
            ),
            (8, 8, 8, 9),
            (4, 12, 16, 7),
            (8, 19, 9, 5),
            (10, 8, 4, 4, 18, 24),
        ),
        (
            "preserve_sugar_order",
            (
                "Order complete packs of sugar to satisfy a grams-per-kilo recipe.",
                "Use a sweeter recipe, subtract stocked packs and order at least one pack by weight.",
            ),
            (
                lambda fruit, ratio, pack, stock: (
                    ((fruit * ratio + pack - 1) // pack) * pack
                ),
                lambda fruit, ratio, pack, stock: max(
                    pack, fruit * (ratio + 55) - stock * pack
                ),
            ),
            (26, 305, 755, 1),
            (24, 350, 263, 4),
            (8, 248, 625, 4),
            (8305, 8605, 8416, 8668, 2500, 625),
        ),
        (
            "preserve_apricot_count",
            (
                "On large orders reject the marked count per crate, otherwise reject that many in total.",
                "Allow three unusable fruits in each crate.",
            ),
            (
                lambda crates, per, marked, threshold: (
                    crates * per - (crates * marked if crates >= threshold else marked)
                ),
                lambda crates, per, marked, threshold: crates * (per - 3),
            ),
            (13, 26, 3, 15),
            (17, 37, 2, 15),
            (5, 38, 4, 8),
            (335, 299, 595, 578, 186, 175),
        ),
        # Picture framing
        (
            "frame_molding_cm",
            (
                "Add a miter allowance on both ends of each molding piece.",
                "Trim one end per piece and include saw loss per cut.",
            ),
            (
                lambda width, height, miter, trim, kerf: (
                    2 * (width + height) + 8 * miter
                ),
                lambda width, height, miter, trim, kerf: (
                    2 * (width + height) + 4 * (trim + kerf)
                ),
            ),
            (67, 85, 5, 8, 2),
            (57, 101, 3, 3, 1),
            (52, 101, 4, 16, 1),
            (344, 344, 340, 332, 338, 374),
        ),
        (
            "frame_retaining_clips",
            (
                "Count a clip per full interval separately on all four edges.",
                "Install corner clusters plus clips only at wider intervals on the long edges.",
            ),
            (
                lambda short, long, spacing, corner: (
                    2 * (short // spacing + long // spacing)
                ),
                lambda short, long, spacing, corner: (
                    4 * corner + 2 * (long // (spacing + 2))
                ),
            ),
            (24, 69, 16, 2),
            (38, 88, 10, 2),
            (40, 71, 8, 1),
            (10, 14, 22, 22, 26, 18),
        ),
        (
            "frame_window_area",
            (
                "Cut a rectangular window inside a uniform mat border.",
                "Cut a square window from the shorter dimension, allowing a total reveal.",
            ),
            (
                lambda width, height, mat, reveal: (
                    (width - 2 * mat) * (height - 2 * mat)
                ),
                lambda width, height, mat, reveal: (min(width, height) - reveal) ** 2,
            ),
            (65, 75, 5, 8),
            (69, 83, 12, 6),
            (94, 62, 7, 17),
            (3575, 3249, 2655, 3969, 3840, 2025),
        ),
        (
            "frame_glazing_fee",
            (
                "Enforce the minimum glazing fee on each frame.",
                "Apply a handling charge to each frame after billing its full area.",
            ),
            (
                lambda frames, area, rate, minimum, add: (
                    frames * max(minimum, area * rate)
                ),
                lambda frames, area, rate, minimum, add: frames * (area * rate + add),
            ),
            (18, 69, 4, 77, 17),
            (5, 68, 6, 81, 24),
            (4, 23, 4, 103, 15),
            (4968, 5274, 2040, 2160, 412, 428),
        ),
        # Leather tooling
        (
            "leather_belt_holes",
            (
                "Begin at one end margin and punch at a fixed spacing up to the opposite margin.",
                "Punch holes in symmetric pairs for every two complete punch intervals.",
            ),
            (
                lambda span, hole, end, punch: 1 + (span - 2 * end) // hole,
                lambda span, hole, end, punch: 2 * (span // (2 * punch)),
            ),
            (180, 15, 7, 13),
            (120, 20, 11, 11),
            (246, 33, 30, 26),
            (12, 12, 5, 10, 6, 8),
        ),
        (
            "leather_rivet_count",
            (
                "Skip one rivet in every row and add a set of decorative studs to the order.",
                "Omit three rivets per belt for the buckle.",
            ),
            (
                lambda belts, rows, points, studs: belts * rows * (points - 1) + studs,
                lambda belts, rows, points, studs: belts * (rows * points - 3),
            ),
            (19, 2, 5, 8),
            (4, 5, 11, 8),
            (11, 2, 7, 10),
            (160, 133, 208, 208, 142, 121),
        ),
        (
            "leather_tag_yield",
            (
                "Cut tags down the hide allowing extra width on each tag and trimming one end.",
                "Turn the pattern by a quarter turn, add a narrow gap and trim both sides.",
            ),
            (
                lambda hide, across, length, width, edge: (
                    ((hide - edge) // length) * (across // (width + edge))
                ),
                lambda hide, across, length, width, edge: (
                    (hide // (width + 1)) * ((across - 2 * edge) // length)
                ),
            ),
            (147, 91, 19, 8, 4),
            (122, 46, 25, 8, 1),
            (63, 46, 22, 9, 1),
            (49, 64, 20, 13, 8, 12),
        ),
        (
            "leather_buckle_bill",
            (
                "Discount only buckles above a quantity threshold by two units each.",
                "Discount every buckle by one unit and bill setup once.",
            ),
            (
                lambda belts, price, break_at, setup: (
                    belts * price - 2 * max(0, belts - break_at)
                ),
                lambda belts, price, break_at, setup: setup + belts * (price - 1),
            ),
            (68, 19, 43, 22),
            (56, 16, 27, 22),
            (49, 9, 53, 27),
            (1242, 1246, 838, 862, 441, 419),
        ),
        # Coffee roasting
        (
            "roaster_bean_grams",
            (
                "Round the roast loss down in grams then retain a sample.",
                "Round the remaining roast weight down after a test percentage loss.",
            ),
            (
                lambda batch, loss, sample, test: (
                    batch - (batch * loss // 100) - sample
                ),
                lambda batch, loss, sample, test: batch * (100 - test) // 100,
            ),
            (1738, 9, 140, 17),
            (1700, 10, 58, 16),
            (2522, 14, 37, 16),
            (1442, 1442, 1472, 1428, 2132, 2118),
        ),
        (
            "roaster_blend_portions",
            (
                "Use the bold portion for dark roast and the mild portion for light roast until one runs out.",
                "Exchange the two recipe weights and count complete portions.",
            ),
            (
                lambda dark, light, bold, mild: min(dark // bold, light // mild),
                lambda dark, light, bold, mild: min(dark // mild, light // bold),
            ),
            (1417, 796, 82, 95),
            (1361, 1423, 68, 103),
            (786, 426, 103, 79),
            (8, 9, 13, 13, 5, 4),
        ),
        (
            "coffee_sampler_kits",
            (
                "Fill kits with equal sample packets and an extra fourteen-gram tasting pouch.",
                "Keep a single reserve and omit the tasting pouch.",
            ),
            (
                lambda coffee, grind, packs, reserve: coffee // (grind * packs + 14),
                lambda coffee, grind, packs, reserve: (
                    (coffee - reserve) // (grind * packs)
                ),
            ),
            (1968, 52, 7, 258),
            (1327, 30, 5, 232),
            (3262, 48, 5, 41),
            (5, 4, 8, 7, 12, 13),
        ),
        (
            "roaster_tin_stickers",
            (
                "Add one test run of stickers for small orders and two for orders meeting the threshold.",
                "Print one extra sticker per tin without test runs.",
            ),
            (
                lambda tins, labels, switch, tests: (
                    tins * labels + (tests if tins < switch else 2 * tests)
                ),
                lambda tins, labels, switch, tests: tins * (labels + 1),
            ),
            (35, 5, 41, 14),
            (44, 4, 19, 10),
            (15, 4, 18, 13),
            (189, 210, 196, 220, 73, 75),
        ),
        # Dioramas
        (
            "diorama_grass_area",
            (
                "Cover the whole rectangular scene except for a full-length road.",
                "Cover the rectangular scene except for a square pond.",
            ),
            (
                lambda long, wide, road, pond: long * (wide - road),
                lambda long, wide, road, pond: long * wide - pond * pond,
            ),
            (50, 27, 2, 10),
            (24, 18, 3, 10),
            (24, 20, 3, 10),
            (1250, 1250, 360, 332, 408, 380),
        ),
        (
            "diorama_figure_batches",
            (
                "Cast figures in shared batches and include a reserve of spare figures.",
                "Cast each scene separately and omit the reserve.",
            ),
            (
                lambda scenes, people, molds, spares: (
                    (scenes * people + spares + molds - 1) // molds
                ),
                lambda scenes, people, molds, spares: (
                    scenes * ((people + molds - 1) // molds)
                ),
            ),
            (11, 8, 11, 2),
            (6, 7, 5, 15),
            (7, 14, 5, 13),
            (9, 11, 12, 12, 23, 21),
        ),
        (
            "diorama_fence_posts",
            (
                "Make a separate fence run for each miniature yard, leaving a gate at the end.",
                "Make one continuous fence with no gates and share the boundary posts.",
            ),
            (
                lambda yards, distance, step, gate: (
                    yards * ((distance - gate + step - 1) // step + 1)
                ),
                lambda yards, distance, step, gate: (
                    1 + (yards * distance + step - 1) // step
                ),
            ),
            (10, 99, 11, 6),
            (8, 145, 11, 6),
            (6, 109, 10, 9),
            (100, 91, 112, 107, 66, 67),
        ),
        (
            "diorama_bench_count",
            (
                "Place one bench in every miniature lane and add a plaza installation at twelve or more blocks.",
                "Place a fixed number of benches in every block.",
            ),
            (
                lambda blocks, lanes, seats, plaza: (
                    blocks * lanes + (plaza if blocks >= 12 else 0)
                ),
                lambda blocks, lanes, seats, plaza: blocks * seats,
            ),
            (5, 5, 10, 28),
            (8, 2, 13, 32),
            (13, 6, 9, 38),
            (25, 50, 16, 104, 116, 117),
        ),
    )
