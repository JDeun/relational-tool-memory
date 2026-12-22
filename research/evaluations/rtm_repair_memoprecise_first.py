"""Integer tool pairs for the first memo-value evaluation set."""


def pairs():
    """Return (tool, purposes, implementations, H, P, Q, expected) records."""
    return (
        # Astronomy
        (
            "observing_cycles",
            (
                "Count full observing cycles with a readout after every exposure.",
                "Count full observing cycles with a single pause per set.",
            ),
            (
                lambda window, exp, count, read, pause: (
                    window // ((exp + read) * count)
                ),
                lambda window, exp, count, read, pause: window // (exp * count + pause),
            ),
            (734, 27, 4, 5, 22),
            (612, 18, 3, 12, 14),
            (915, 16, 5, 3, 41),
            (5, 5, 6, 9, 9, 7),
        ),
        (
            "effective_focal_length",
            (
                "Round the focal length in mm after a percentage reduction.",
                "Give the focal length in mm after a fixed reduction.",
            ),
            (
                lambda focal, pct, shift: (focal * (100 - pct) + 50) // 100,
                lambda focal, pct, shift: focal - shift,
            ),
            (807, 24, 112),
            (635, 20, 127),
            (482, 15, 56),
            (613, 695, 508, 508, 410, 426),
        ),
        (
            "usable_detector_pixels",
            (
                "Count pixels after trimming all four edges by the same width.",
                "Count pixels after masking a rectangular defect.",
            ),
            (
                lambda w, h, edge, dx, dy: (w - 2 * edge) * (h - 2 * edge),
                lambda w, h, edge, dx, dy: w * h - dx * dy,
            ),
            (307, 512, 5, 108, 125),
            (800, 471, 15, 108, 143),
            (738, 417, 11, 201, 69),
            (149094, 143684, 339570, 361356, 282820, 293877),
        ),
        (
            "survey_star_count",
            (
                "Estimate total stars using the mean of the inner and outer samples.",
                "Estimate total stars giving the inner sample twice the weight.",
            ),
            (
                lambda fields, inner, outer: (fields * (inner + outer) + 1) // 2,
                lambda fields, inner, outer: (fields * (inner * 2 + outer) + 1) // 3,
            ),
            (28, 107, 253),
            (11, 89, 61),
            (36, 234, 316),
            (5040, 4359, 825, 876, 9900, 9408),
        ),
        # Music and audio production
        (
            "echo_delay_ms",
            (
                "Round the dotted eighth note delay at the session tempo to ms.",
                "Round the tape delay from head spacing and tape speed to ms.",
            ),
            (
                lambda bpm, mm, speed: (45000 + bpm // 2) // bpm,
                lambda bpm, mm, speed: (1000 * mm + speed // 2) // speed,
            ),
            (120, 114, 304),
            (136, 198, 382),
            (163, 233, 611),
            (375, 375, 331, 518, 276, 381),
        ),
        (
            "studio_charge",
            (
                "Bill the session for each started hour.",
                "Bill by the minute with a setup fee.",
            ),
            (
                lambda mins, hourly, rate, setup: ((mins + 59) // 60) * hourly,
                lambda mins, hourly, rate, setup: mins * rate + setup,
            ),
            (113, 150, 2, 37),
            (174, 103, 1, 135),
            (86, 87, 2, 44),
            (300, 263, 309, 309, 174, 216),
        ),
        (
            "loop_playback_ms",
            (
                "Time repeated clips in ms with a crossfade at each join.",
                "Time repeated clips in whole ms after syncing their beats to tempo.",
            ),
            (
                lambda n, clip, fade, beats, bpm: n * clip - (n - 1) * fade,
                lambda n, clip, fade, beats, bpm: n * beats * 60000 // bpm,
            ),
            (14, 742, 68, 2, 151),
            (7, 583, 19, 1, 123),
            (31, 896, 41, 2, 172),
            (9504, 11125, 3967, 3414, 26546, 21627),
        ),
        (
            "stem_export_files",
            (
                "Count exports for individual tracks and group buses.",
                "Count exports for paired tracks and each effects return.",
            ),
            (
                lambda tracks, groups, returns: tracks + groups,
                lambda tracks, groups, returns: (tracks + 1) // 2 + returns,
            ),
            (13, 4, 12),
            (38, 8, 16),
            (21, 3, 16),
            (17, 19, 46, 35, 24, 27),
        ),
        # Video
        (
            "contact_sheet_tiles",
            (
                "Fit full thumbnails on a contact sheet in their native orientation.",
                "Fit full thumbnails on a contact sheet after a quarter turn.",
            ),
            (
                lambda w, h, tw, th: (w // tw) * (h // th),
                lambda w, h, tw, th: (w // th) * (h // tw),
            ),
            (825, 483, 135, 124),
            (917, 456, 231, 111),
            (611, 378, 139, 196),
            (18, 18, 12, 8, 4, 6),
        ),
        (
            "sequence_duration",
            (
                "Time a sequence with handles trimmed from both ends of every shot.",
                "Time the full shots with overlapping transitions and end credits.",
            ),
            (
                lambda shots, span, trim, overlap, credits: shots * (span - 2 * trim),
                lambda shots, span, trim, overlap, credits: (
                    shots * span - (shots - 1) * overlap + credits
                ),
            ),
            (5, 76, 8, 11, 14),
            (8, 34, 3, 9, 15),
            (17, 31, 2, 3, 19),
            (300, 350, 224, 224, 459, 498),
        ),
        (
            "video_upload_seconds",
            (
                "Round up upload time from clip seconds and target bitrate in Mbps.",
                "Round up upload time from the measured file size in MB.",
            ),
            (
                lambda secs, mbps, size, uplink: (secs * mbps + uplink - 1) // uplink,
                lambda secs, mbps, size, uplink: (8 * size + uplink - 1) // uplink,
            ),
            (11, 313, 522, 272),
            (27, 188, 431, 57),
            (19, 439, 685, 105),
            (13, 16, 90, 61, 80, 53),
        ),
        (
            "subtitle_character_limit",
            (
                "Limit subtitle characters by line width after both side margins.",
                "Limit subtitle characters by cue duration and reading speed.",
            ),
            (
                lambda width, margin, cell, frames, fps: (width - 2 * margin) // cell,
                lambda width, margin, cell, frames, fps: frames * 15 // fps,
            ),
            (742, 61, 16, 51, 25),
            (624, 48, 21, 113, 50),
            (882, 68, 19, 87, 60),
            (38, 30, 25, 33, 39, 21),
        ),
        # Food service
        (
            "banquet_portions",
            (
                "Count portions using a fixed number of cuts per tray.",
                "Count whole portions from the combined tray weight in grams.",
            ),
            (
                lambda trays, cuts, grams, serving: trays * cuts,
                lambda trays, cuts, grams, serving: trays * grams // serving,
            ),
            (7, 18, 813, 45),
            (13, 11, 804, 84),
            (6, 23, 927, 47),
            (126, 126, 143, 124, 138, 118),
        ),
        (
            "server_tip_share",
            (
                "Give a server's whole cash share in proportion to hours worked.",
                "Give a server's whole cash share under an equal split.",
            ),
            (
                lambda pool, shift, staff, hours: pool * shift // hours,
                lambda pool, shift, staff, hours: pool // staff,
            ),
            (315, 6, 5, 42),
            (427, 8, 7, 56),
            (513, 9, 8, 63),
            (45, 63, 61, 61, 73, 64),
        ),
        (
            "catering_juice_urns",
            (
                "Plan full urns for twelve ounces per adult and six per child.",
                "Plan full urns for one standard cup per guest.",
            ),
            (
                lambda adults, kids, cup, urn: (
                    (12 * adults + 6 * kids + urn - 1) // urn
                ),
                lambda adults, kids, cup, urn: ((adults + kids) * cup + urn - 1) // urn,
            ),
            (172, 51, 8, 144),
            (42, 93, 10, 128),
            (69, 134, 11, 188),
            (17, 13, 9, 11, 9, 12),
        ),
        (
            "bakery_finish_minutes",
            (
                "Find when both parallel ovens finish their assigned batches.",
                "Time all batches in one high-speed oven including its warmup.",
            ),
            (
                lambda a, b, slow, fast, warm: max(a, b) * slow,
                lambda a, b, slow, fast, warm: (a + b) * fast + warm,
            ),
            (21, 5, 37, 19, 28),
            (8, 9, 26, 17, 43),
            (4, 15, 41, 23, 33),
            (777, 522, 234, 332, 615, 470),
        ),
        # Animation
        (
            "drawing_budget",
            (
                "Count distinct drawings with a fixed frame hold.",
                "Count key poses plus the inbetweens in each gap.",
            ),
            (
                lambda frames, hold, keys, between: (frames + hold - 1) // hold,
                lambda frames, hold, keys, between: keys + (keys - 1) * between,
            ),
            (145, 4, 13, 2),
            (262, 2, 25, 3),
            (188, 3, 18, 4),
            (37, 37, 131, 97, 63, 86),
        ),
        (
            "tween_position",
            (
                "Find the whole pixel position using linear interpolation.",
                "Find the whole pixel position using quadratic ease-in.",
            ),
            (
                lambda start, end, t, span: start + (end - start) * t // span,
                lambda start, end, t, span: start + (end - start) * t**2 // span**2,
            ),
            (687, 244, 14, 31),
            (173, 178, 2, 31),
            (712, 38, 39, 57),
            (486, 596, 173, 173, 250, 396),
        ),
        (
            "loop_end_frame",
            (
                "Find the last frame of ping-pong cycles without doubled endpoints.",
                "Find the last frame of forward cycles with an extra hold per cycle.",
            ),
            (
                lambda first, span, cycles, hold: first + 2 * (span - 1) * cycles - 1,
                lambda first, span, cycles, hold: first + (span + hold) * cycles - 1,
            ),
            (63, 12, 9, 16),
            (237, 29, 4, 8),
            (104, 73, 7, 21),
            (260, 314, 460, 384, 1111, 761),
        ),
        (
            "live_particles",
            (
                "Count surviving particles from continuous emission each frame.",
                "Count surviving particles from bursts ending on the current frame.",
            ),
            (
                lambda age, life, rate, gap, burst: min(age, life) * rate,
                lambda age, life, rate, gap, burst: (
                    ((min(age, life) + gap - 1) // gap) * burst
                ),
            ),
            (213, 61, 16, 9, 158),
            (79, 131, 23, 14, 214),
            (385, 74, 8, 5, 53),
            (976, 1106, 1817, 1284, 592, 795),
        ),
        # Games
        (
            "armor_damage",
            (
                "Total damage from repeated hits with armor applied each time.",
                "Total damage from a single empowered hit against armor.",
            ),
            (
                lambda power, armor, hits, bonus: max(0, power - armor) * hits,
                lambda power, armor, hits, bonus: max(0, power + bonus - armor),
            ),
            (112, 19, 4, 279),
            (186, 58, 3, 146),
            (97, 21, 6, 248),
            (372, 372, 384, 274, 456, 324),
        ),
        (
            "travel_points",
            (
                "Price a route at four points per diagonal and three per straight step.",
                "Price a straight-step route at three points per step less a road rebate.",
            ),
            (
                lambda dx, dy, rebate: 3 * max(dx, dy) + min(dx, dy),
                lambda dx, dy, rebate: 3 * (dx + dy) - rebate,
            ),
            (17, 32, 41),
            (15, 29, 30),
            (48, 33, 17),
            (113, 106, 102, 102, 177, 226),
        ),
        (
            "quest_experience",
            (
                "Award base experience plus a growing bonus for each consecutive quest.",
                "Award base experience plus a fixed prize for each completed quest pack.",
            ),
            (
                lambda n, base, step, pack, prize: n * base + n * (n - 1) * step // 2,
                lambda n, base, step, pack, prize: n * base + (n // pack) * prize,
            ),
            (8, 345, 12, 4, 261),
            (17, 122, 15, 5, 434),
            (13, 219, 21, 3, 352),
            (3096, 3282, 4114, 3376, 4485, 4255),
        ),
        (
            "crafting_yield",
            (
                "Count shields forged from three bars and two straps apiece.",
                "Count shields made from salvaged cores with one strap each.",
            ),
            (
                lambda bars, straps, cores: min(bars // 3, straps // 2),
                lambda bars, straps, cores: min(cores, straps),
            ),
            (196, 82, 67),
            (503, 379, 128),
            (286, 347, 405),
            (41, 67, 167, 128, 95, 347),
        ),
        # Weather
        (
            "precipitation_total",
            (
                "Add rain to the liquid equivalent of snow at a ten-to-one ratio.",
                "Correct a melted gauge reading for a known collection loss.",
            ),
            (
                lambda rain, snow, gauge, loss: rain + (snow + 5) // 10,
                lambda rain, snow, gauge, loss: gauge + loss,
            ),
            (167, 139, 175, 6),
            (31, 227, 63, 4),
            (86, 316, 93, 12),
            (181, 181, 54, 67, 118, 105),
        ),
        (
            "daily_cloud_cover",
            (
                "Round the simple mean of day and night cloud percentages.",
                "Round average cloud cover weighted by daylight and darkness hours.",
            ),
            (
                lambda day, night, light: (day + night + 1) // 2,
                lambda day, night, light: (
                    (day * light + night * (24 - light) + 12) // 24
                ),
            ),
            (83, 22, 16),
            (57, 36, 12),
            (16, 91, 7),
            (53, 63, 47, 47, 54, 69),
        ),
        (
            "station_pressure_forecast",
            (
                "Project pressure from the change over the last hour.",
                "Project pressure from the average hourly change over six hours.",
            ),
            (
                lambda now, prior, earlier, hrs: now + (now - prior) * hrs,
                lambda now, prior, earlier, hrs: now + (now - earlier) * hrs // 6,
            ),
            (881, 878, 874, 5),
            (934, 936, 942, 11),
            (752, 756, 741, 3),
            (896, 886, 912, 919, 740, 757),
        ),
        (
            "storm_track_km",
            (
                "Estimate whole km traveled using the latest speed throughout.",
                "Estimate whole km traveled with speed changing linearly.",
            ),
            (
                lambda mins, initial, latest: mins * latest // 60,
                lambda mins, initial, latest: mins * (initial + latest) // 120,
            ),
            (251, 39, 57),
            (63, 87, 41),
            (417, 28, 46),
            (238, 200, 43, 67, 319, 257),
        ),
        # Ecology
        (
            "population_estimate",
            (
                "Estimate population from marked animals and the recapture sample.",
                "Estimate population by scaling a representative plot count.",
            ),
            (
                lambda marked, caught, repeats, count, plots: (
                    marked * caught // repeats
                ),
                lambda marked, caught, repeats, count, plots: count * plots,
            ),
            (63, 48, 14, 27, 8),
            (109, 81, 37, 19, 15),
            (238, 95, 53, 23, 21),
            (216, 216, 238, 285, 426, 483),
        ),
        (
            "surviving_seedlings",
            (
                "Subtract recorded losses from the initial planting.",
                "Round the expected count from the sampled survival percentage.",
            ),
            (
                lambda planted, lost, pct: planted - lost,
                lambda planted, lost, pct: (planted * pct + 50) // 100,
            ),
            (617, 144, 82),
            (345, 69, 80),
            (921, 93, 76),
            (473, 506, 276, 276, 828, 700),
        ),
        (
            "habitat_sample_area",
            (
                "Find the sampled strip area after excluding a gap along the transect.",
                "Sum the areas of nonoverlapping square quadrats.",
            ),
            (
                lambda length, gap, width, side, n: (length - gap) * width,
                lambda length, gap, width, side, n: side**2 * n,
            ),
            (567, 83, 9, 7, 42),
            (136, 21, 8, 6, 34),
            (312, 47, 4, 5, 58),
            (4356, 2058, 920, 1224, 1060, 1450),
        ),
        (
            "bird_detections_per_hour",
            (
                "Calculate whole hourly detections for the first survey site.",
                "Calculate whole hourly detections pooling both survey sites.",
            ),
            (
                lambda birds, mins, extra, more_mins: 60 * birds // mins,
                lambda birds, mins, extra, more_mins: (
                    60 * (birds + extra) // (mins + more_mins)
                ),
            ),
            (107, 72, 61, 93),
            (48, 132, 87, 55),
            (163, 114, 64, 143),
            (89, 61, 21, 43, 85, 52),
        ),
    )
