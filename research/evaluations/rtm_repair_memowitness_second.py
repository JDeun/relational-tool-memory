"""Integer procedures for eight observation and measurement fields."""

FIELDS = (
    "radio interferometry",
    "multibeam bathymetry",
    "seismic reflection",
    "wind farms",
    "tidal gauges",
    "glaciology",
    "chromatography",
    "microscopy",
)


def pairs():
    """Provide two procedures, two probes, a query and fixed output pairs per tool."""
    return (
        # Radio interferometry
        (
            "array_active_dishes",
            (
                "Subtract failed dishes and the dishes held in reserve.",
                "Limit the working dishes to the correlator capacity after failures.",
            ),
            (
                lambda dishes, failed, spare, limit: dishes - failed - spare,
                lambda dishes, failed, spare, limit: min(dishes - failed, limit),
            ),
            (382, 35, 16, 331),
            (434, 35, 18, 505),
            (322, 26, 12, 437),
            (331, 331, 381, 399, 284, 296),
        ),
        (
            "array_band_bins",
            (
                "Remove pilot bins after splitting the band into full bins.",
                "Discard a guard band before binning the remaining bandwidth.",
            ),
            (
                lambda band, width, pilots, guard: band // width - pilots,
                lambda band, width, pilots, guard: (band - guard) // width,
            ),
            (1121, 9, 5, 73),
            (566, 27, 3, 90),
            (629, 21, 2, 10),
            (119, 116, 17, 17, 27, 29),
        ),
        (
            "array_correlations",
            (
                "Correlate each antenna with every other active antenna exactly once.",
                "Correlate each antenna with every reference dish in a separate array.",
            ),
            (
                lambda dishes, idle, refs: (dishes - idle) * (dishes - idle - 1) // 2,
                lambda dishes, idle, refs: dishes * refs,
            ),
            (400, 25, 216),
            (468, 14, 244),
            (404, 19, 219),
            (70125, 86400, 102831, 114192, 73920, 88476),
        ),
        (
            "fringe_phase_tick",
            (
                "Apply the tracking delay before wrapping the tick counter.",
                "Advance the tick counter by the phase offset before wrapping.",
            ),
            (
                lambda ticks, cycle, delay, advance: (ticks - delay) % cycle,
                lambda ticks, cycle, delay, advance: (ticks + advance) % cycle,
            ),
            (749, 13, 14, 9),
            (283, 61, 16, 9),
            (737, 34, 3, 3),
            (7, 4, 23, 48, 20, 26),
        ),
        # Multibeam bathymetry
        (
            "sounding_intervals",
            (
                "Count complete intervals along the transect and include the origin.",
                "Sound a shorter transect with a finer spacing, excluding the origin.",
            ),
            (
                lambda length, pitch, gap, fine: length // pitch + 1,
                lambda length, pitch, gap, fine: (length - gap) // fine,
            ),
            (688, 29, 56, 26),
            (528, 31, 58, 23),
            (656, 26, 7, 9),
            (24, 24, 18, 20, 26, 72),
        ),
        (
            "swath_extent",
            (
                "Combine port and starboard widths and subtract the shared strip.",
                "Trim the wider side to match the narrower side and join them.",
            ),
            (
                lambda port, starboard, shared: port + starboard - shared,
                lambda port, starboard, shared: 2 * min(port, starboard),
            ),
            (342, 276, 77),
            (328, 366, 38),
            (315, 389, 71),
            (541, 552, 656, 656, 633, 630),
        ),
        (
            "bottom_path_mm",
            (
                "Halve the two-way distance at the nominal sound speed in metres per second.",
                "Remove transducer delay in milliseconds and use the calibrated speed.",
            ),
            (
                lambda millis, nominal, delay, calibrated: millis * nominal // 2,
                lambda millis, nominal, delay, calibrated: (
                    (millis - delay) * calibrated // 2
                ),
            ),
            (1283, 1450, 19, 1477),
            (672, 1467, 11, 1476),
            (998, 1443, 18, 1551),
            (930175, 933464, 492912, 487818, 720057, 759990),
        ),
        (
            "sonar_packets",
            (
                "Pack the entire set of soundings together at a fixed packet capacity.",
                "Allocate two separate packets for each group of pings, including a partial group.",
            ),
            (
                lambda pings, beams, capacity, group: -(-(pings * beams) // capacity),
                lambda pings, beams, capacity, group: 2 * -(-pings // group),
            ),
            (203, 37, 394, 14),
            (859, 98, 320, 9),
            (1018, 28, 447, 11),
            (20, 30, 264, 192, 64, 186),
        ),
        # Seismic reflection
        (
            "seismic_trace_sets",
            (
                "Count complete shot sets including auxiliary traces.",
                "Discard dead traces before grouping the remaining traces into active sets.",
            ),
            (
                lambda traces, active, aux, dead: traces // (active + aux),
                lambda traces, active, aux, dead: (traces - dead) // active,
            ),
            (2383, 71, 1, 4),
            (1164, 44, 1, 221),
            (2324, 55, 10, 130),
            (33, 33, 25, 21, 35, 39),
        ),
        (
            "reflector_sample_tick",
            (
                "Subtract the static shift before scaling down to sample ticks.",
                "Scale the unshifted arrival and then add a fixed timing correction.",
            ),
            (
                lambda arrival, shift, step, coarse, correction: (
                    (arrival - shift) // step
                ),
                lambda arrival, shift, step, coarse, correction: (
                    arrival // coarse + correction
                ),
            ),
            (618, 26, 15, 20, 13),
            (680, 14, 14, 17, 7),
            (449, 16, 17, 23, 16),
            (39, 43, 47, 47, 25, 35),
        ),
        (
            "geophone_spread",
            (
                "Measure the spread of evenly spaced geophones between endpoints.",
                "Measure two equal arms with a central access gap.",
            ),
            (
                lambda receivers, pitch, arm, gap: (receivers - 1) * pitch,
                lambda receivers, pitch, arm, gap: 2 * arm + gap,
            ),
            (529, 1, 1333, 49),
            (641, 6, 745, 56),
            (648, 5, 840, 16),
            (528, 2715, 3840, 1546, 3235, 1696),
        ),
        (
            "seismic_mute_tail",
            (
                "Retain samples between two excluded end windows.",
                "Keep a specified percentage of the original samples, dropping any partial sample.",
            ),
            (
                lambda samples, start, end, percent: samples - start - end,
                lambda samples, start, end, percent: samples * percent // 100,
            ),
            (542, 77, 48, 74),
            (479, 13, 10, 76),
            (849, 47, 18, 91),
            (417, 401, 456, 364, 784, 772),
        ),
        # Wind farms
        (
            "turbine_uptime_minutes",
            (
                "Count icing and servicing as separate outages.",
                "Overlap the shorter outage with the longer one, then allow restart time.",
            ),
            (
                lambda minutes, icing, service, restart: minutes - icing - service,
                lambda minutes, icing, service, restart: (
                    minutes - max(icing, service) - restart
                ),
            ),
            (1170, 62, 31, 31),
            (908, 65, 25, 6),
            (589, 13, 20, 47),
            (1077, 1077, 818, 837, 556, 522),
        ),
        (
            "farm_export_kw",
            (
                "Remove cable losses before applying the export cap.",
                "Curtail generation by a fixed amount without a cap.",
            ),
            (
                lambda generation, loss, cap, cut: min(generation - loss, cap),
                lambda generation, loss, cap, cut: generation - cut,
            ),
            (807, 43, 551, 4),
            (494, 49, 496, 49),
            (593, 5, 711, 16),
            (551, 803, 445, 445, 588, 577),
        ),
        (
            "turbine_energy_blocks",
            (
                "Pool all generation before rounding down to whole energy blocks.",
                "Round generation down per turbine at a smaller block size, then sum.",
            ),
            (
                lambda energy, turbines, block, local: energy * turbines // block,
                lambda energy, turbines, block, local: energy // local * turbines,
            ),
            (370, 6, 69, 68),
            (680, 20, 42, 40),
            (562, 15, 46, 44),
            (32, 30, 323, 340, 183, 180),
        ),
        (
            "wind_dispatch_kw",
            (
                "Divert a fixed amount when power reaches the dispatch threshold.",
                "Keep a standing fraction for internal loads and round the export down.",
            ),
            (
                lambda power, threshold, diversion, denominator: (
                    power - (diversion if power >= threshold else 0)
                ),
                lambda power, threshold, diversion, denominator: (
                    power * (denominator - 1) // denominator
                ),
            ),
            (698, 308, 30, 8),
            (748, 680, 36, 12),
            (887, 412, 142, 13),
            (668, 610, 712, 685, 745, 818),
        ),
        # Tidal gauges
        (
            "gauge_chart_level",
            (
                "Add the chart datum offset and subtract measured sensor drift.",
                "Use a single surveyed offset to convert the raw level to chart height.",
            ),
            (
                lambda level, offset, drift, surveyed: level + offset - drift,
                lambda level, offset, drift, surveyed: level + surveyed,
            ),
            (1112, 33, 9, 24),
            (1173, 29, 4, 5),
            (240, 25, 8, 7),
            (1136, 1136, 1198, 1178, 257, 247),
        ),
        (
            "tide_event_count",
            (
                "Report only complete gauge cycles after a settling period.",
                "Round up all gauge cycles over the full window at a longer period.",
            ),
            (
                lambda window, settling, period, long: (window - settling) // period,
                lambda window, settling, period, long: -(-window // long),
            ),
            (1180, 73, 18, 19),
            (369, 61, 41, 55),
            (1171, 11, 42, 46),
            (61, 63, 7, 7, 27, 26),
        ),
        (
            "gauge_float_height",
            (
                "Subtract the lower stop from the reading and clamp at the upper travel limit.",
                "Report the difference between the reading and the local low tide.",
            ),
            (
                lambda level, stop, travel, low: min(level - stop, travel),
                lambda level, stop, travel, low: level - low,
            ),
            (679, 175, 627, 157),
            (501, 123, 338, 180),
            (422, 37, 570, 42),
            (504, 522, 338, 321, 385, 380),
        ),
        (
            "tide_rise_per_hour",
            (
                "Estimate whole millimetres per hour over the entire rising tide.",
                "Discard the initial jump and omit the first hour.",
            ),
            (
                lambda rise, hours, jump: rise // hours,
                lambda rise, hours, jump: (rise - jump) // (hours - 1),
            ),
            (315, 8, 77),
            (1333, 7, 95),
            (404, 5, 124),
            (39, 34, 190, 206, 80, 70),
        ),
        # Glaciology
        (
            "ice_core_archive",
            (
                "Store all drilled core except the weathered top and fractured base.",
                "Store a fixed length per accepted core section.",
            ),
            (
                lambda length, top, base, sections, keep: length - top - base,
                lambda length, top, base, sections, keep: sections * keep,
            ),
            (964, 30, 34, 6, 150),
            (921, 25, 34, 8, 110),
            (955, 53, 55, 6, 149),
            (900, 900, 862, 880, 847, 894),
        ),
        (
            "glacier_stake_retreat",
            (
                "Subtract the previous stake height and the snowfall correction.",
                "Use the exposed stake height relative to a survey benchmark.",
            ),
            (
                lambda exposed, previous, snow, benchmark: exposed - previous - snow,
                lambda exposed, previous, snow, benchmark: exposed - benchmark,
            ),
            (434, 151, 28, 125),
            (738, 250, 28, 278),
            (399, 141, 25, 142),
            (255, 309, 460, 460, 233, 257),
        ),
        (
            "meltwater_samples",
            (
                "Fill as many containers as possible after removing the rinse volume.",
                "Fill the field kit up to its capacity using a different bottle size.",
            ),
            (
                lambda volume, rinse, flask, capacity, bottle: (
                    (volume - rinse) // flask
                ),
                lambda volume, rinse, flask, capacity, bottle: min(
                    capacity, volume // bottle
                ),
            ),
            (906, 78, 92, 30, 36),
            (733, 38, 87, 20, 18),
            (2016, 58, 51, 33, 23),
            (9, 25, 7, 20, 38, 33),
        ),
        (
            "ice_radar_depth",
            (
                "Convert a two-way radar time to whole depth units at the nominal speed.",
                "Use a fixed depth conversion factor after a surface timing adjustment.",
            ),
            (
                lambda ticks, speed, lag, factor: ticks * speed // 2,
                lambda ticks, speed, lag, factor: (ticks - lag) * factor,
            ),
            (507, 12, 42, 8),
            (820, 7, 42, 4),
            (857, 14, 4, 5),
            (3042, 3720, 2870, 3112, 5999, 4265),
        ),
        # Chromatography
        (
            "chromatogram_area",
            (
                "Remove the baseline from every bin of a rectangular peak.",
                "Deduct one background area from the integrated peak.",
            ),
            (
                lambda height, bins, baseline, background: (height - baseline) * bins,
                lambda height, bins, baseline, background: height * bins - background,
            ),
            (745, 11, 30, 330),
            (579, 25, 20, 154),
            (676, 14, 19, 200),
            (7865, 7865, 13975, 14321, 9198, 9264),
        ),
        (
            "eluent_vials",
            (
                "Discard the startup flow before counting completely filled vials.",
                "Set aside a specified number of completely filled vials after dispensing.",
            ),
            (
                lambda volume, startup, size, reserve: (volume - startup) // size,
                lambda volume, startup, size, reserve: volume // size - reserve,
            ),
            (1386, 5, 15, 4),
            (741, 87, 48, 2),
            (725, 43, 34, 7),
            (92, 88, 13, 13, 20, 14),
        ),
        (
            "injection_queue",
            (
                "Time each injection including a separate rinse.",
                "Add a batch conditioning period once before running the queue.",
            ),
            (
                lambda duration, injections, rinse, setup: (
                    (duration + rinse) * injections
                ),
                lambda duration, injections, rinse, setup: (
                    duration * injections + setup
                ),
            ),
            (662, 17, 34, 77),
            (715, 15, 42, 443),
            (797, 10, 7, 368),
            (11832, 11331, 11355, 11168, 8040, 8338),
        ),
        (
            "retention_index",
            (
                "Normalize the retention time against the reference time in thousandths.",
                "Express retention beyond the solvent front as thousandths of the front time.",
            ),
            (
                lambda retention, standard, front: retention * 1000 // standard,
                lambda retention, standard, front: (retention - front) * 1000 // front,
            ),
            (889, 251, 222),
            (1168, 686, 210),
            (684, 368, 209),
            (3541, 3004, 1702, 4561, 1858, 2272),
        ),
        # Microscopy
        (
            "microscope_mosaic_width",
            (
                "Keep the first image intact and subtract overlaps at all joins.",
                "Crop each image to the same tile width before joining.",
            ),
            (
                lambda pixels, frames, overlap, tile: (
                    pixels * frames - (frames - 1) * overlap
                ),
                lambda pixels, frames, overlap, tile: tile * frames,
            ),
            (610, 2, 70, 575),
            (477, 3, 44, 476),
            (817, 3, 59, 642),
            (1150, 1150, 1343, 1428, 2333, 1926),
        ),
        (
            "focus_plane_count",
            (
                "Include the starting plane, then step through the full depth.",
                "Include both ends and the interior planes on a grid over a cropped depth.",
            ),
            (
                lambda depth, step, trim, pitch: 1 + depth // step,
                lambda depth, step, trim, pitch: 1 + -(-(depth - trim) // pitch),
            ),
            (861, 38, 8, 17),
            (867, 29, 42, 29),
            (575, 19, 40, 8),
            (23, 52, 30, 30, 31, 68),
        ),
        (
            "slide_scan_tiles",
            (
                "Orient rectangular tiles with their long edge along the slide width.",
                "Rotate all tiles by a quarter turn.",
            ),
            (
                lambda width, height, long, short: (width // long) * (height // short),
                lambda width, height, long, short: (width // short) * (height // long),
            ),
            (315, 737, 52, 37),
            (1094, 693, 123, 37),
            (1134, 522, 106, 58),
            (114, 112, 144, 145, 90, 76),
        ),
        (
            "microscope_exposure",
            (
                "Expose every field for the same duration and add a fixed setup time.",
                "Increase exposure by a fixed amount for every field after the first.",
            ),
            (
                lambda duration, fields, setup, increase: duration * fields + setup,
                lambda duration, fields, setup, increase: (
                    duration * fields + (fields - 1) * increase
                ),
            ),
            (553, 13, 384, 27),
            (490, 17, 352, 19),
            (261, 12, 407, 17),
            (7573, 7513, 8682, 8634, 3539, 3319),
        ),
    )
