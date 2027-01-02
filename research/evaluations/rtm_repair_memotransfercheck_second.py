"""Paired arithmetic procedures for eight additional fields in R7966."""

FIELDS = (
    "stone masonry",
    "basket weaving",
    "chocolate making",
    "wind chimes",
    "fossil preparation",
    "hot air balloons",
    "brass casting",
    "bonsai",
)


def pairs():
    """Return tool names, descriptions, implementations, inputs and paired outputs."""
    return (
        # Stone masonry
        (
            "coping_run_cm",
            (
                "Lay coping blocks with a seam at every interior join.",
                "Butt the coping blocks together and add one return piece at each end.",
            ),
            (
                lambda blocks, width, seam, end: blocks * width + (blocks - 1) * seam,
                lambda blocks, width, seam, end: blocks * width + 2 * end,
            ),
            (5, 22, 5, 10),
            (5, 41, 5, 13),
            (19, 40, 2, 11),
            (130, 130, 225, 231, 796, 782),
        ),
        (
            "gate_pier_height_cm",
            (
                "Stack a pier with a mortar bed only between successive courses.",
                "Stack one fewer dry course and fit identical base and cap stones.",
            ),
            (
                lambda courses, block, bed, cap: courses * block + (courses - 1) * bed,
                lambda courses, block, bed, cap: (courses - 1) * block + 2 * cap,
            ),
            (6, 30, 2, 32),
            (5, 34, 2, 21),
            (11, 17, 2, 33),
            (190, 214, 178, 178, 207, 236),
        ),
        (
            "slate_treads",
            (
                "Cut each slab separately into folded steps with one rise and one tread.",
                "Join the usable strips and allow twice the rise for each step.",
            ),
            (
                lambda slabs, run, rise, depth: slabs * (run // (rise + depth)),
                lambda slabs, run, rise, depth: (slabs * run) // (2 * rise),
            ),
            (21, 214, 20, 31),
            (3, 253, 28, 26),
            (13, 213, 27, 26),
            (84, 112, 12, 13, 52, 51),
        ),
        (
            "keystone_finish_minutes",
            (
                "Prepare each keystone separately and dress all its edges.",
                "Prepare the batch once and buff every side of every stone.",
            ),
            (
                lambda arches, sides, edge, prep, buff: arches * (sides * edge + prep),
                lambda arches, sides, edge, prep, buff: prep + arches * sides * buff,
            ),
            (3, 9, 7, 24, 17),
            (3, 9, 14, 20, 19),
            (7, 4, 3, 18, 22),
            (261, 483, 438, 533, 210, 634),
        ),
        # Basket weaving
        (
            "basket_uprights",
            (
                "Install reeds on opposite pairs of sides and add corner bundles.",
                "Use four equal bundles of ribs for a round base.",
            ),
            (
                lambda long, short, corner, ribs: 2 * (long + short) + 4 * corner,
                lambda long, short, corner, ribs: 4 * ribs,
            ),
            (9, 7, 4, 12),
            (16, 5, 3, 14),
            (11, 3, 1, 9),
            (48, 48, 54, 56, 32, 36),
        ),
        (
            "willow_rim_cm",
            (
                "Lap each turn of willow once around a rectangular rim.",
                "Wrap a rim with one long edge and three short edges, adding four joint laps in total.",
            ),
            (
                lambda length, width, lap, turns: turns * (2 * (length + width) + lap),
                lambda length, width, lap, turns: (
                    turns * (3 * width + length) + 4 * lap
                ),
            ),
            (22, 16, 12, 5),
            (38, 29, 9, 2),
            (40, 25, 9, 3),
            (440, 398, 286, 286, 417, 381),
        ),
        (
            "basket_handle_beads",
            (
                "String one set of beads between successive handle knots.",
                "Weave a bead into both sides of each braid repeat.",
            ),
            (
                lambda handles, knots, beads, braid: handles * (knots - 1) * beads,
                lambda handles, knots, beads, braid: handles * braid * 2,
            ),
            (17, 4, 4, 12),
            (5, 5, 11, 11),
            (6, 2, 4, 12),
            (204, 408, 220, 110, 24, 144),
        ),
        (
            "reed_mat_yield",
            (
                "Cut mats across the warp with fringe on both ends of the length.",
                "Rotate the mat and leave a fringe allowance on one edge of each dimension.",
            ),
            (
                lambda warp, weft, width, length, fringe: (
                    (warp // width) * (weft // (length + 2 * fringe))
                ),
                lambda warp, weft, width, length, fringe: (
                    (warp // (length + fringe)) * (weft // (width + fringe))
                ),
            ),
            (88, 115, 13, 23, 3),
            (109, 146, 30, 42, 6),
            (88, 129, 21, 34, 2),
            (18, 21, 6, 8, 12, 10),
        ),
        # Chocolate making
        (
            "chocolate_loaf_bars",
            (
                "Trim both ends of a chocolate loaf and slice the rest without loss.",
                "Keep both ends and lose chocolate only in the gaps between slices.",
            ),
            (
                lambda loaf, trim, bar, kerf: (loaf - 2 * trim) // bar,
                lambda loaf, trim, bar, kerf: (loaf + kerf) // (bar + kerf),
            ),
            (294, 13, 38, 4),
            (322, 18, 21, 1),
            (232, 14, 35, 2),
            (7, 7, 13, 14, 5, 6),
        ),
        (
            "chocolate_mold_grams",
            (
                "Weigh out a tray reserve in addition to the rated fill of each well.",
                "Overfill each well by a fixed extra mass with no tray reserve.",
            ),
            (
                lambda trays, wells, size, reserve, extra: (
                    trays * (wells * size + reserve)
                ),
                lambda trays, wells, size, reserve, extra: (
                    trays * wells * (size + extra)
                ),
            ),
            (3, 11, 94, 38, 8),
            (9, 11, 157, 44, 4),
            (11, 6, 148, 40, 3),
            (3216, 3366, 15939, 15939, 10208, 9966),
        ),
        (
            "chocolate_sleeve_length",
            (
                "Cut paper sleeves with one seam for each bar.",
                "Wrap pairs side by side with four folds of seam allowance per pair, padding any odd pair.",
            ),
            (
                lambda bars, width, height, seam: bars * (2 * (width + height) + seam),
                lambda bars, width, height, seam: (
                    ((bars + 1) // 2) * (4 * width + 2 * height + 4 * seam)
                ),
            ),
            (39, 56, 23, 12),
            (13, 46, 24, 16),
            (13, 54, 20, 13),
            (6630, 6360, 2028, 2072, 2093, 2156),
        ),
        (
            "chocolate_stamp_sessions",
            (
                "Stamp all bars in sessions using a single platen.",
                "Cull rejected bars first and run two small platen loads in each session.",
            ),
            (
                lambda bars, reject, single, double: (bars + single - 1) // single,
                lambda bars, reject, single, double: (
                    ((bars - reject + double - 1) // double + 1) // 2
                ),
            ),
            (80, 17, 7, 9),
            (85, 4, 10, 3),
            (95, 16, 17, 9),
            (12, 4, 9, 14, 6, 5),
        ),
        # Wind chimes
        (
            "chime_tube_cm",
            (
                "Cut a run of tubes increasing in length by a fixed step.",
                "Make equal tubes with the same extension on each one.",
            ),
            (
                lambda tubes, base, step, extra: (
                    tubes * base + step * tubes * (tubes - 1) // 2
                ),
                lambda tubes, base, step, extra: tubes * (base + extra),
            ),
            (12, 43, 2, 11),
            (4, 48, 2, 15),
            (8, 21, 1, 7),
            (648, 648, 204, 252, 196, 224),
        ),
        (
            "chime_cord_cm",
            (
                "Loop a cord with three knot allowances over each wind chime pipe.",
                "Allow two knots per loop plus a single cord around the support ring.",
            ),
            (
                lambda pipes, drop, knot, ring: pipes * (2 * drop + 3 * knot),
                lambda pipes, drop, knot, ring: 2 * pipes * (drop + knot) + ring,
            ),
            (11, 25, 6, 20),
            (6, 35, 5, 30),
            (8, 41, 5, 63),
            (748, 702, 510, 510, 776, 799),
        ),
        (
            "chime_rail_holes",
            (
                "Drill a line of holes with a margin on both ends.",
                "Use paired holes at the end of each complete step that includes a gap and a rim allowance.",
            ),
            (
                lambda span, pitch, rim, gap: 1 + (span - 2 * rim) // pitch,
                lambda span, pitch, rim, gap: 2 * (span // (pitch + gap + rim)),
            ),
            (225, 27, 14, 2),
            (181, 12, 14, 3),
            (245, 11, 5, 7),
            (8, 10, 13, 12, 22, 20),
        ),
        (
            "chime_listening_seconds",
            (
                "Let each strike fade fully and pause between distinct notes.",
                "Play each note as a cluster and allow a pause for every strike in that cluster.",
            ),
            (
                lambda notes, strikes, decay, pause: (
                    notes * strikes * decay + (notes - 1) * pause
                ),
                lambda notes, strikes, decay, pause: notes * (decay + strikes * pause),
            ),
            (7, 5, 11, 4),
            (12, 7, 4, 4),
            (5, 5, 15, 4),
            (409, 217, 380, 384, 391, 175),
        ),
        # Fossil preparation
        (
            "fossil_case_capacity",
            (
                "Reserve label spaces once in each fossil drawer.",
                "Leave a fixed number of spaces empty in every row.",
            ),
            (
                lambda drawers, rows, cells, labels, blanks: (
                    drawers * (rows * cells - labels)
                ),
                lambda drawers, rows, cells, labels, blanks: (
                    drawers * rows * (cells - blanks)
                ),
            ),
            (6, 8, 15, 8, 1),
            (11, 3, 6, 7, 1),
            (9, 7, 16, 8, 2),
            (672, 672, 121, 165, 936, 882),
        ),
        (
            "shale_preparation_minutes",
            (
                "Brush individual shale fragments and rinse in full or partial bath loads.",
                "Rinse each fragment individually and dry the collection together.",
            ),
            (
                lambda pieces, brush, rinse, bath, dry: (
                    pieces * brush + ((pieces + bath - 1) // bath) * rinse
                ),
                lambda pieces, brush, rinse, bath, dry: pieces * rinse + dry,
            ),
            (20, 9, 16, 3, 20),
            (17, 15, 15, 11, 30),
            (28, 9, 6, 14, 20),
            (292, 340, 285, 285, 264, 188),
        ),
        (
            "fossil_grid_squares",
            (
                "Count full sampling squares with edge borders and a central strip in each direction.",
                "Give each sampling square its own strip on one length and one width.",
            ),
            (
                lambda length, width, side, border: (
                    ((length - 3 * border) // side) * ((width - 3 * border) // side)
                ),
                lambda length, width, side, border: (
                    (length // (side + border)) * (width // (side + border))
                ),
            ),
            (27, 46, 8, 4),
            (53, 40, 8, 4),
            (25, 19, 9, 3),
            (4, 6, 15, 12, 1, 2),
        ),
        (
            "shell_cast_volume",
            (
                "Subtract shell cavities and add backing to every cast.",
                "Fill blocks without inserts and include a single mixing loss.",
            ),
            (
                lambda shells, block, cavity, back, waste: (
                    shells * (block - cavity + back)
                ),
                lambda shells, block, cavity, back, waste: shells * block + waste,
            ),
            (15, 13, 9, 10, 34),
            (14, 50, 5, 6, 53),
            (5, 12, 5, 5, 8),
            (210, 229, 714, 753, 60, 68),
        ),
        # Hot air balloons
        (
            "balloon_gore_panels",
            (
                "Join full fabric gores and add the patch panels.",
                "Shorten each gore by one band and cut full spare gores.",
            ),
            (
                lambda gores, bands, patches, spares: gores * bands + patches,
                lambda gores, bands, patches, spares: (
                    gores * (bands - 1) + spares * bands
                ),
            ),
            (14, 4, 10, 6),
            (17, 7, 6, 6),
            (7, 7, 6, 6),
            (66, 66, 125, 144, 55, 84),
        ),
        (
            "balloon_festival_badges",
            (
                "Print one festival badge for each crew member and each host.",
                "Prepare a fixed number of badge pairs for every balloon team.",
            ),
            (
                lambda teams, crew, hosts, pairs: teams * crew + hosts,
                lambda teams, crew, hosts, pairs: 2 * teams * pairs,
            ),
            (9, 7, 20, 3),
            (15, 7, 15, 4),
            (10, 9, 17, 3),
            (83, 54, 120, 120, 107, 60),
        ),
        (
            "basket_pennant_cm",
            (
                "Trim one string around the basket with an extra allowance per flag.",
                "Use separate pennant strings of one stride with a trim at each end.",
            ),
            (
                lambda length, width, stride, flags, trim: (
                    2 * (length + width) + flags * trim
                ),
                lambda length, width, stride, flags, trim: flags * (stride + 2 * trim),
            ),
            (123, 87, 14, 15, 2),
            (94, 71, 15, 18, 6),
            (129, 75, 10, 11, 3),
            (450, 270, 438, 486, 441, 176),
        ),
        (
            "balloon_parade_minutes",
            (
                "Schedule one wave per full or partial group with a single opening delay.",
                "Stagger individual parade entries by a fixed interval and include the final wave duration.",
            ),
            (
                lambda pilots, group, wave, interval, delay: (
                    ((pilots + group - 1) // group) * wave + delay
                ),
                lambda pilots, group, wave, interval, delay: (
                    (pilots - 1) * interval + wave
                ),
            ),
            (43, 4, 10, 2, 6),
            (47, 7, 8, 1, 7),
            (63, 8, 10, 5, 16),
            (116, 94, 63, 54, 96, 320),
        ),
        # Brass casting
        (
            "brass_tree_grams",
            (
                "Use a separate casting stem for each brass blank.",
                "Connect each blank to one shared brass trunk with a small clip.",
            ),
            (
                lambda parts, blank, stem, trunk, clip: parts * (blank + stem),
                lambda parts, blank, stem, trunk, clip: parts * (blank + clip) + trunk,
            ),
            (5, 65, 5, 20, 1),
            (18, 69, 4, 29, 6),
            (13, 66, 6, 33, 6),
            (350, 350, 1314, 1379, 936, 969),
        ),
        (
            "brass_mold_sets",
            (
                "Count mold sets for the requested pieces plus test runners, using one cavity per gate.",
                "Add one cavity to each set and include reserve sets.",
            ),
            (
                lambda pieces, runners, gates, reserve: (
                    (pieces + runners + gates - 1) // gates
                ),
                lambda pieces, runners, gates, reserve: (
                    (pieces + gates) // (gates + 1) + reserve
                ),
            ),
            (101, 7, 14, 8),
            (145, 9, 6, 5),
            (106, 7, 4, 3),
            (8, 15, 26, 26, 29, 25),
        ),
        (
            "brass_bellows_strokes",
            (
                "Prime at the start of every heat and maintain a fixed pulse count per round.",
                "Prime once and add two strokes to every round.",
            ),
            (
                lambda heats, rounds, pulses, priming: (
                    heats * (priming + rounds * pulses)
                ),
                lambda heats, rounds, pulses, priming: (
                    priming + heats * rounds * (pulses + 2)
                ),
            ),
            (14, 3, 9, 8),
            (10, 9, 12, 12),
            (19, 7, 3, 10),
            (490, 470, 1200, 1272, 589, 675),
        ),
        (
            "brass_polish_cost",
            (
                "Charge by the number of faces polished on every piece.",
                "Charge a flat price per tray plus a finish sample fee for each position on one tray.",
            ),
            (
                lambda trays, pieces, face, rate, flat: trays * pieces * face * rate,
                lambda trays, pieces, face, rate, flat: trays * flat + pieces * rate,
            ),
            (8, 6, 5, 6, 38),
            (15, 4, 3, 4, 98),
            (9, 9, 2, 9, 90),
            (1440, 340, 720, 1486, 1458, 891),
        ),
        # Bonsai
        (
            "bonsai_training_wire",
            (
                "Add one wire coil for each limb.",
                "Span every limb once and include two long anchors on the trunk.",
            ),
            (
                lambda limbs, reach, coil, anchor: limbs * (reach + coil),
                lambda limbs, reach, coil, anchor: limbs * reach + 2 * anchor,
            ),
            (8, 44, 7, 28),
            (8, 47, 11, 39),
            (4, 57, 2, 39),
            (408, 408, 464, 454, 236, 306),
        ),
        (
            "bonsai_pot_liters",
            (
                "Measure the soil and drainage layer volumes for all pots.",
                "Measure soil only and add a fixed number of spare bags.",
            ),
            (
                lambda pots, soil, drainage, spare, bag: pots * (soil + drainage),
                lambda pots, soil, drainage, spare, bag: pots * soil + spare * bag,
            ),
            (8, 4, 1, 2, 16),
            (14, 10, 2, 4, 7),
            (13, 5, 2, 2, 8),
            (40, 64, 168, 168, 91, 81),
        ),
        (
            "bonsai_cutting_trays",
            (
                "Discard unfit shoots on each tree and assign separate trays to each parent tree.",
                "Mix all cuttings across trees before filling trays without discarding shoots.",
            ),
            (
                lambda trees, shoots, cells, rejects: (
                    trees * ((shoots - rejects + cells - 1) // cells)
                ),
                lambda trees, shoots, cells, rejects: (
                    (trees * shoots + cells - 1) // cells
                ),
            ),
            (8, 11, 16, 1),
            (11, 7, 6, 2),
            (14, 6, 5, 2),
            (8, 6, 11, 13, 14, 17),
        ),
        (
            "bonsai_exhibit_tags",
            (
                "Print one tag per tree and a title for each bench.",
                "Allocate a set of cards per row plus two bench labels.",
            ),
            (
                lambda benches, rows, trees, cards: benches * rows * trees + benches,
                lambda benches, rows, trees, cards: benches * (rows * cards + 2),
            ),
            (9, 9, 8, 6),
            (8, 3, 8, 6),
            (7, 4, 6, 5),
            (657, 504, 200, 160, 175, 154),
        ),
    )
