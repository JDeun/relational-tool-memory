"""Paired craft and workshop rules for a disjoint 32-tool panel."""

FIELDS = (
    "coin minting",
    "grain milling",
    "rope making",
    "hat blocking",
    "pipe organ building",
    "spring winding",
    "zipper assembly",
    "pencil making",
)


def pairs():
    """Return two implementations, two original observations and the target."""
    return (
        # Coin minting
        (
            "mint_blank_yield",
            (
                "Stamp blanks from all sheets and discard a single batch of rejects.",
                "Set aside a strip from each sheet and use all blanks from the rest.",
            ),
            (
                lambda sheets, blanks, rejects, strip: sheets * blanks - rejects,
                lambda sheets, blanks, rejects, strip: sheets * (blanks - strip),
            ),
            (10, 22, 40, 4),
            (25, 46, 14, 4),
            (20, 47, 10, 5),
            (180, 180, 1136, 1050, 930, 840),
        ),
        (
            "mint_die_life",
            (
                "Replace the die after its remaining strikes are exhausted.",
                "Retire the die after a fixed number of complete press runs.",
            ),
            (
                lambda rating, used, runs, size: rating - used,
                lambda rating, used, runs, size: runs * size,
            ),
            (100, 54, 8, 11),
            (136, 28, 6, 18),
            (170, 59, 5, 14),
            (46, 88, 108, 108, 111, 70),
        ),
        (
            "mint_roll_total",
            (
                "Count the full rolls filled from the available pieces.",
                "Add the reserve coins and remove any missing pieces before rolling.",
            ),
            (
                lambda pieces, size, reserve, missing: pieces // size,
                lambda pieces, size, reserve, missing: (
                    (pieces + reserve - missing) // size
                ),
            ),
            (98, 24, 4, 18),
            (142, 16, 7, 2),
            (148, 9, 8, 3),
            (4, 3, 8, 9, 16, 17),
        ),
        (
            "mint_display_trays",
            (
                "Pack the blanks in square trays with no empty spaces.",
                "Fill smaller single-row trays and set the first tray aside for inspection.",
            ),
            (
                lambda coins, side, row: coins // (side * side),
                lambda coins, side, row: coins // row - 1,
            ),
            (89, 6, 19),
            (109, 5, 23),
            (106, 4, 11),
            (2, 3, 4, 3, 6, 8),
        ),
        # Grain milling
        (
            "flour_sifted_weight",
            (
                "Keep the flour after removing the bran and germ.",
                "Keep the flour after a single measured sifting loss.",
            ),
            (
                lambda grain, bran, germ, loss: grain - bran - germ,
                lambda grain, bran, germ, loss: grain - loss,
            ),
            (142, 11, 4, 15),
            (130, 13, 6, 29),
            (111, 14, 7, 12),
            (127, 127, 111, 101, 90, 99),
        ),
        (
            "mill_pass_minutes",
            (
                "Run one slow pass with a cleaning interval at the end.",
                "Run the same quantity through a pair of faster milling passes.",
            ),
            (
                lambda grain, slow, clean, fast: (grain + slow - 1) // slow + clean,
                lambda grain, slow, clean, fast: 2 * ((grain + fast - 1) // fast),
            ),
            (118, 4, 5, 6),
            (142, 7, 3, 12),
            (184, 6, 5, 13),
            (35, 40, 24, 24, 36, 30),
        ),
        (
            "mill_sack_remainder",
            (
                "Set aside the surplus after filling all the large sacks.",
                "Keep a fixed sample and set aside the surplus from small sacks.",
            ),
            (
                lambda flour, large, sample, small: flour % large,
                lambda flour, large, sample, small: sample + (flour - sample) % small,
            ),
            (138, 16, 3, 12),
            (142, 17, 5, 10),
            (125, 26, 5, 10),
            (10, 6, 6, 12, 21, 5),
        ),
        (
            "oat_blend_batches",
            (
                "Use two parts of oats and one part of barley per batch.",
                "Use one part of oats and two parts of barley per batch.",
            ),
            (
                lambda oats, barley, part: min(oats // (2 * part), barley // part),
                lambda oats, barley, part: min(oats // part, barley // (2 * part)),
            ),
            (112, 165, 15),
            (73, 115, 17),
            (71, 105, 8),
            (3, 5, 2, 3, 4, 6),
        ),
        # Rope making
        (
            "rope_twist_turns",
            (
                "Count the twists made over the whole length less the turns that unwind.",
                "Apply a tighter twist only to the middle span.",
            ),
            (
                lambda length, pitch, loose, ends: length * pitch - loose,
                lambda length, pitch, loose, ends: (length - ends) * (pitch + 1),
            ),
            (39, 5, 33, 12),
            (22, 3, 10, 10),
            (33, 8, 27, 8),
            (162, 162, 56, 48, 237, 225),
        ),
        (
            "hawser_unspliced_span",
            (
                "Allow the same overlap at each join between consecutive sections.",
                "Deduct the measured total splice loss from all the sections.",
            ),
            (
                lambda pieces, span, overlap, loss: (
                    pieces * span - (pieces - 1) * overlap
                ),
                lambda pieces, span, overlap, loss: pieces * span - loss,
            ),
            (5, 22, 3, 7),
            (10, 29, 5, 45),
            (7, 20, 6, 11),
            (98, 103, 245, 245, 104, 129),
        ),
        (
            "rope_coil_reach",
            (
                "Deploy the shorter of the line and the reel limit.",
                "Pay out the line except for the required anchor wraps.",
            ),
            (
                lambda line, limit, wraps, core: min(line, limit),
                lambda line, limit, wraps, core: line - wraps * core,
            ),
            (195, 112, 6, 8),
            (152, 128, 6, 10),
            (190, 56, 2, 12),
            (112, 147, 128, 92, 56, 166),
        ),
        (
            "braid_finished_length",
            (
                "Trim both ends of the shortest strand.",
                "Braid the two longer strands and allow for a knot.",
            ),
            (
                lambda red, blue, green, trim, knot: min(red, blue, green) - 2 * trim,
                lambda red, blue, green, trim, knot: (
                    red
                    + blue
                    + green
                    - min(red, blue, green)
                    - max(red, blue, green)
                    - knot
                ),
            ),
            (85, 77, 109, 6, 31),
            (81, 57, 96, 5, 9),
            (101, 75, 119, 2, 16),
            (65, 54, 47, 72, 71, 85),
        ),
        # Hat blocking
        (
            "hat_crown_height",
            (
                "Remove the brim turn and crown crease from the felt depth.",
                "Form a crown to the block height, leaving the base allowance unused.",
            ),
            (
                lambda depth, brim, crease, block, base: depth - brim - crease,
                lambda depth, brim, crease, block, base: block - base,
            ),
            (34, 8, 4, 24, 2),
            (29, 13, 3, 19, 5),
            (34, 5, 3, 24, 1),
            (22, 22, 13, 14, 26, 23),
        ),
        (
            "hat_band_cut",
            (
                "Fit a plain band with extra ribbon at the join.",
                "Shorten an elastic band to fit and add the bow length.",
            ),
            (
                lambda head, join, tension, bow: head + join,
                lambda head, join, tension, bow: head - tension + bow,
            ),
            (56, 7, 3, 5),
            (47, 3, 3, 6),
            (56, 2, 4, 10),
            (63, 58, 50, 50, 58, 62),
        ),
        (
            "hat_steam_time",
            (
                "Steam each hat in sequence under a single hood.",
                "Steam hats in full or partial racks with one warmup period.",
            ),
            (
                lambda hats, hood, rack, cycle, warm: hats * hood,
                lambda hats, hood, rack, cycle, warm: (
                    ((hats + rack - 1) // rack) * cycle + warm
                ),
            ),
            (10, 2, 5, 18, 2),
            (13, 3, 3, 11, 3),
            (30, 3, 6, 17, 8),
            (20, 38, 39, 58, 90, 93),
        ),
        (
            "hat_rim_stitches",
            (
                "Stitch both brim borders with a single gap at the back.",
                "Stitch the outer border plus a decorative run of the specified length.",
            ),
            (
                lambda inner, outer, gap, accent: inner + outer - gap,
                lambda inner, outer, gap, accent: outer + accent,
            ),
            (52, 90, 7, 23),
            (67, 96, 3, 31),
            (58, 83, 11, 37),
            (135, 113, 160, 127, 130, 120),
        ),
        # Pipe organ building
        (
            "organ_rank_pipe_count",
            (
                "Add a full rank of pedal pipes to the manual pipes.",
                "Install an extra manual rank with shared bass pipes omitted.",
            ),
            (
                lambda keys, ranks, pedal, shared: keys * ranks + pedal,
                lambda keys, ranks, pedal, shared: keys * (ranks + 1) - shared,
            ),
            (58, 7, 27, 31),
            (50, 7, 21, 30),
            (63, 9, 19, 24),
            (433, 433, 371, 370, 586, 606),
        ),
        (
            "organ_chest_width",
            (
                "Leave a fixed margin on both sides of a row of equal sockets.",
                "Space the socket centers evenly, then add the last socket width.",
            ),
            (
                lambda count, socket, margin, pitch: count * socket + 2 * margin,
                lambda count, socket, margin, pitch: (count - 1) * pitch + socket,
            ),
            (9, 10, 13, 13),
            (11, 19, 5, 20),
            (9, 21, 20, 23),
            (116, 114, 219, 219, 229, 205),
        ),
        (
            "organ_bellows_folds",
            (
                "Cut the folded bellows leaves from a single strip of cloth.",
                "Piece together two shorter strips before cutting leaves.",
            ),
            (
                lambda strip, short, seam, leaf: strip // leaf,
                lambda strip, short, seam, leaf: (2 * short - seam) // leaf,
            ),
            (140, 61, 7, 8),
            (154, 76, 5, 11),
            (161, 67, 7, 15),
            (17, 14, 14, 13, 10, 8),
        ),
        (
            "organ_stop_price",
            (
                "Bill the console stops individually with a fitting fee.",
                "Bill stop sets in groups of four, including any incomplete set.",
            ),
            (
                lambda stops, unit, fee, bundle: stops * unit + fee,
                lambda stops, unit, fee, bundle: ((stops + 3) // 4) * bundle,
            ),
            (34, 13, 52, 180),
            (31, 41, 38, 197),
            (8, 44, 54, 171),
            (494, 1620, 1309, 1576, 406, 342),
        ),
        # Spring winding
        (
            "spring_active_coils",
            (
                "Exclude the same number of inactive turns at each end.",
                "Count complete working turns inside the available winding height.",
            ),
            (
                lambda turns, closed, height, pitch: turns - 2 * closed,
                lambda turns, closed, height, pitch: height // pitch,
            ),
            (23, 1, 171, 8),
            (25, 2, 150, 6),
            (23, 3, 165, 6),
            (21, 21, 21, 25, 17, 27),
        ),
        (
            "spring_wire_cut",
            (
                "Allow extra wire for both identical end hooks.",
                "Add a single loop and a short tail to the coil wire.",
            ),
            (
                lambda turns, wrap, hook, tail: turns * wrap + 2 * hook,
                lambda turns, wrap, hook, tail: (turns + 1) * wrap + tail,
            ),
            (28, 27, 19, 14),
            (39, 38, 27, 16),
            (27, 15, 10, 16),
            (794, 797, 1536, 1536, 425, 436),
        ),
        (
            "spring_compressed_height",
            (
                "Compress the spring to the requested height or the solid height, whichever is greater.",
                "Apply a fixed compression to the original free height.",
            ),
            (
                lambda target, turns, wire, free, compression: max(
                    target, turns * wire
                ),
                lambda target, turns, wire, free, compression: free - compression,
            ),
            (60, 21, 2, 72, 26),
            (51, 11, 3, 85, 48),
            (69, 25, 2, 91, 21),
            (60, 46, 51, 37, 69, 70),
        ),
        (
            "spring_pair_packs",
            (
                "Make matched packs using the same count from each winding lot.",
                "Combine both lots and discard test springs before packing.",
            ),
            (
                lambda left, right, count, tests: min(left, right) // count,
                lambda left, right, count, tests: (left + right - tests) // (2 * count),
            ),
            (83, 89, 8, 19),
            (49, 77, 5, 11),
            (53, 46, 9, 14),
            (10, 9, 9, 11, 5, 4),
        ),
        # Zipper assembly
        (
            "zipper_tooth_pairs",
            (
                "Count complete pitches after fitting two identical end stops.",
                "Keep the requested number of matched pairs and add a spare segment.",
            ),
            (
                lambda length, stop, pitch, request, spare: (
                    (length - 2 * stop) // pitch
                ),
                lambda length, stop, pitch, request, spare: request + spare,
            ),
            (126, 10, 4, 20, 6),
            (100, 4, 4, 38, 3),
            (192, 14, 4, 37, 2),
            (26, 26, 23, 41, 41, 39),
        ),
        (
            "zipper_tape_stock",
            (
                "Cut paired tapes to length and leave two equal extensions on each tape.",
                "Allow a single long extension per tape and add a separate pull tab.",
            ),
            (
                lambda length, end, extension, tab: 2 * (length + 2 * end),
                lambda length, end, extension, tab: 2 * (length + extension) + tab,
            ),
            (71, 4, 2, 7),
            (64, 7, 12, 4),
            (34, 8, 2, 3),
            (158, 153, 156, 156, 100, 75),
        ),
        (
            "zipper_slider_sets",
            (
                "Fit one slider on each single-ended chain and two on each long chain.",
                "Fit one slider per chain, plus a fixed repair stock.",
            ),
            (
                lambda single, long, replacements: single + 2 * long,
                lambda single, long, replacements: single + long + replacements,
            ),
            (11, 6, 31),
            (37, 26, 7),
            (49, 17, 12),
            (23, 48, 89, 70, 83, 78),
        ),
        (
            "zipper_block_gap",
            (
                "Split the remaining space evenly between two end stops.",
                "Use the remainder after fitting complete tooth blocks.",
            ),
            (
                lambda length, chain, block: (length - chain) // 2,
                lambda length, chain, block: length % block,
            ),
            (152, 121, 23),
            (103, 70, 18),
            (125, 100, 18),
            (15, 14, 16, 13, 12, 17),
        ),
        # Pencil making
        (
            "pencil_slats_needed",
            (
                "Use two narrow slats per full or partial batch of pencils.",
                "Allow for a fixed number of damaged pencils before cutting pairs of wider slats.",
            ),
            (
                lambda quantity, narrow, damaged, wide: (
                    2 * ((quantity + narrow - 1) // narrow)
                ),
                lambda quantity, narrow, damaged, wide: (
                    2 * ((quantity + damaged + wide - 1) // wide)
                ),
            ),
            (119, 6, 39, 8),
            (70, 7, 43, 11),
            (80, 6, 28, 7),
            (40, 40, 20, 22, 28, 32),
        ),
        (
            "pencil_core_span",
            (
                "Leave equal exposed lengths of wood at either end of a pencil.",
                "Allow for an eraser socket and the sharpened tip.",
            ),
            (
                lambda body, inset, socket, tip: body - 2 * inset,
                lambda body, inset, socket, tip: body - socket - tip,
            ),
            (121, 8, 11, 8),
            (118, 8, 7, 9),
            (191, 13, 8, 11),
            (105, 102, 102, 102, 165, 172),
        ),
        (
            "pencil_paint_time",
            (
                "Apply the base coats and finish with a single varnish pass.",
                "Repeat the paint and drying cycle after every base coat.",
            ),
            (
                lambda coats, paint, varnish, dry: coats * paint + varnish,
                lambda coats, paint, varnish, dry: coats * (paint + dry),
            ),
            (8, 13, 24, 9),
            (4, 17, 12, 6),
            (4, 5, 23, 4),
            (128, 176, 80, 92, 43, 36),
        ),
        (
            "pencil_tin_surplus",
            (
                "Count the pencils left after filling the display tins.",
                "Deduct samples first and pack the remaining pencils in larger boxes.",
            ),
            (
                lambda pencils, tin, samples, box: pencils % tin,
                lambda pencils, tin, samples, box: (pencils - samples) % box,
            ),
            (175, 10, 9, 32),
            (181, 14, 8, 18),
            (77, 13, 18, 17),
            (5, 6, 13, 11, 12, 8),
        ),
    )
