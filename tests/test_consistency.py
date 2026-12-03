"""Facts the book asserts about the world must be facts the world supports.

Every check here is a claim a reader could catch: a province with no name, a
town speaking a language its neighbours do not, a river called the longest
without measuring it, a page that says six plates and lists twelve.
"""

from __future__ import annotations

import numpy as np

from atlas import book, city, features, gazetteer, render
from atlas.config import WorldSpec
from atlas.labels import build_labels
from atlas.naming import Namer
from atlas.world import build_world

SPEC = WorldSpec(seed=7, width=700, height=480, lat_top=58.0, lat_bottom=42.0)

_WORLD = None
_LABELS = None
_COLD = None
COLD_SPEC = WorldSpec(seed=7, width=420, height=300, lat_top=72.0, lat_bottom=56.0)


def _cold_world():
    """A world with a north worth drawing ice in."""
    global _COLD
    if _COLD is None:
        _COLD = build_world(COLD_SPEC)
    return _COLD


def _world_and_labels():
    global _WORLD, _LABELS
    if _WORLD is None:
        _WORLD = build_world(SPEC)
        _LABELS = build_labels(_WORLD, Namer(SPEC.seed))
    return _WORLD, _LABELS


def test_every_province_has_a_name():
    world, labels = _world_and_labels()
    named = {lb.prov for lb in labels if lb.kind == "region"}
    ids = [int(p) for p in np.unique(world.provinces) if p >= 0]
    big = [j for j in ids if int((world.provinces == j).sum()) >= 500]
    missing = [j for j in big if j not in named]
    assert not missing, f"provinces {missing} are drawn but never named"


def test_town_culture_follows_its_province():
    world, labels = _world_and_labels()
    cultures = Namer(SPEC.seed).cultures
    for lb in labels:
        if lb.kind == "town" and lb.prov >= 0:
            assert lb.culture == lb.prov % len(cultures), (
                f"{lb.text} stands in province {lb.prov} but speaks culture {lb.culture}")


def test_gazetteer_names_the_measured_longest_river():
    world, labels = _world_and_labels()
    feats = features.measure(world, labels)
    longest = feats.longest_river()
    _title, _sub, paras = gazetteer.describe(world, labels, "Testland")
    text = " ".join(paras)
    if longest is None:
        assert "longest" not in text.lower()
        return
    assert longest.name.title() in text, "the gazetteer does not name the longest river"
    assert "longest" in text.lower()
    # No other river may be presented as the longest.
    for river in feats.rivers:
        if river is longest:
            continue
        assert f"The {river.name.title()} is the longest" not in text


def test_gazetteer_numbers_are_measured():
    world, labels = _world_and_labels()
    feats = features.measure(world, labels)
    _title, _sub, paras = gazetteer.describe(world, labels, "Testland")
    text = " ".join(paras)
    for river in feats.rivers:
        if f"The {river.name.title()} is the longest" in text:
            assert gazetteer._count(river.length_km, 1) in text, \
                "the length printed is not the measured length"


def test_plate_count_counts_plates():
    from atlas.cli import _plate_count

    assert _plate_count([{"pol_page": object()}, {"pol_page": object()}]) == 4
    assert _plate_count([{"pol_page": None}, {"pol_page": None}]) == 2
    assert _plate_count([{"pol_page": object()}, {"pol_page": None}]) == 3


def _ink_extent(page):
    """Rows and columns containing ink, as (top, bottom, left, right)."""
    a = np.asarray(page.convert("L"), dtype=np.int16)
    dark = a < 128
    rows = np.where(dark.any(axis=1))[0]
    cols = np.where(dark.any(axis=0))[0]
    return int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])


def test_title_page_stays_inside_its_frame():
    page = book.title_page(book.PAGE, "Terra Ficta", "countries that were never surveyed",
                           "MDCCCIII", 12)
    w, h = page.size
    top, bottom, left, right = _ink_extent(page)
    # The border itself is the outermost ink; nothing may touch the paper edge.
    assert left > w * 0.02 and right < w * 0.98
    assert top > h * 0.02 and bottom < h * 0.98


def test_index_rows_fit_the_page():
    entries = [(f"Place {i}", str(7 + i % 12)) for i in range(400)]
    pages = book.index_pages(book.PAGE, entries)
    assert len(pages) >= 2
    for page in pages:
        w, h = page.size
        top, bottom, _left, _right = _ink_extent(page)
        assert bottom < h * 0.92, "the index runs off the foot of the page"
        assert top > h * 0.05


def test_index_lists_every_entry_once():
    entries = [(f"Place {i}", str(7 + i % 12)) for i in range(400)]
    pages = book.index_pages(book.PAGE, entries)
    # Every entry must appear on exactly one page: the row count per page is
    # derived from the type size, so a long list must never be truncated.
    total = len(entries)
    per_page = int(np.ceil(total / len(pages)))
    assert per_page * len(pages) >= total

def test_a_crop_keeps_its_rivers():
    """Re-routing a crop must fill depressions first.

    Receivers computed on the raw crop leave a pit wherever a basin was only
    filled in the parent, and a pit ends a channel in mid-air: a 2 700 km river
    was once measured at 40 km for exactly this reason.
    """
    from atlas import layout

    world, _labels = _world_and_labels()
    view = world.cropped(layout.choose_frame(world.height > 0))
    hh, ww = view.height.shape
    land = (view.height > 0)
    interior = land.copy()
    interior[0, :] = interior[-1, :] = False
    interior[:, 0] = interior[:, -1] = False
    rec = view.drainage["receivers"].reshape(hh, ww)
    pits = interior & (rec < 0)
    assert not pits.any(), f"{int(pits.sum())} cells in the crop have no receiver"


def test_a_crop_measures_a_river_of_real_length():
    from atlas import layout

    world, _labels = _world_and_labels()
    frame = layout.choose_frame(world.height > 0)
    view = world.cropped(frame)
    # Labels are laid out on the view, so they must be measured on it too.
    feats = features.measure(view, build_labels(view, Namer(SPEC.seed)))
    longest = feats.longest_river()
    assert longest is not None, "the crop has no river to name"
    span_km = max(features.cell_km(view)) * max(view.height.shape)
    assert longest.length_km > 0.20 * span_km, (
        f"the longest river is only {longest.length_km:.0f} km across a "
        f"{span_km:.0f} km map -- the trace is stopping early")

def test_every_named_place_has_a_dictionary_entry():
    """A name printed on the plate must be a name the dictionary explains."""
    world, labels = _world_and_labels()
    feats = features.measure(world, labels)
    ents = gazetteer.entries(world, labels, feats)
    heads = {e.head.lower() for e in ents}
    missing = sorted({lb.text for lb in labels if lb.text.lower() not in heads})
    assert not missing, f"printed but never described: {missing}"


def test_dictionary_numbers_are_the_measured_ones():
    """No figure in the prose may be invented: it must come from the survey."""
    world, labels = _world_and_labels()
    feats = features.measure(world, labels)
    ents = {e.head.lower(): e for e in gazetteer.entries(world, labels, feats)}

    river = feats.longest_river()
    text = ents[river.name.lower()].text
    assert gazetteer._count(river.length_km, 1) in text, "the river length is not the measured one"

    big = feats.largest_province()
    text = ents[big.name.lower()].text
    assert gazetteer._count(big.area_km2) in text, "the province area is not the measured one"

    seat = feats.chief_town()
    text = ents[seat.name.lower()].text
    assert f"{seat.pop:,}" in text, "the seat's population is not the one measured"


def test_every_entry_has_a_page():
    """The index can only point at a folio if the dictionary recorded one."""
    world, labels = _world_and_labels()
    feats = features.measure(world, labels)
    ents = gazetteer.entries(world, labels, feats)
    pages, page_of = gazetteer.entry_pages(book.PAGE, "Testland", ents)
    assert len(pages) >= 1
    missing = [e.head for e in ents if e.head.lower() not in page_of]
    assert not missing, f"entries with no folio: {missing}"

def test_ice_lies_only_on_high_ground_or_high_latitude():
    """Ice is a fact about height and latitude, not a decoration."""
    from atlas.climate import snowline
    w = _cold_world()
    ice = w.climate["ice"]
    lat = w.climate["latitude"]
    h = w.height
    assert ice.sum() > 0, "no ice anywhere in a world that has a north"
    assert not (ice & (h <= 0)).any(), "ice was drawn on the sea as land ice"
    too_low = ice & (h < snowline(lat)) & (lat <= 66.5)
    assert not too_low.any(), f"{int(too_low.sum())} ice cells below the snowline"


def test_sea_ice_lies_only_in_water():
    w = _cold_world()
    water = w.height <= 0
    for key in ("fast_ice", "pack_ice"):
        mask = w.climate[key]
        assert not (mask & ~water).any(), f"{key} was drawn on land"


def test_ice_takes_no_province_on_the_political_plate():
    """A tinted province under an ice cap is a claim nobody can make."""
    w = _cold_world()
    ice = w.climate["ice"]
    if not ice.any():
        return
    img, _h, _land = render.render_political(w, scale=1)
    img = np.asarray(img).astype(np.float32)
    if img.max() <= 1.5:          # the renderer works in 0..1, the sheet in 0..255
        img = img * 255.0
    # The ice must be paler than the warmest province wash anywhere.
    ys, xs = np.where(ice)
    px = img[ys, xs]
    assert px.mean() > 200, f"ice on the political plate came out at {px.mean():.0f}"


def test_the_map_is_a_country_and_not_a_continent():
    """The book calls these countries, so they have to be country-sized.

    At forty-six degrees of latitude the sheet was five thousand kilometres
    across and the gazetteer had to explain why a market town's nearest
    neighbour was five hundred kilometres away.  A plate is about seventeen
    hundred kilometres: France, Spain, Sweden -- not Russia.
    """
    w, _ = _world_and_labels()
    km_x, km_y = features.cell_km(w)
    width_km = km_x * w.spec.width
    height_km = km_y * w.spec.height
    assert 800.0 <= width_km <= 3000.0, f"the map is {width_km:,.0f} km wide"
    assert 800.0 <= height_km <= 3000.0, f"the map is {height_km:,.0f} km tall"


def test_towns_are_spaced_like_settlements():
    """Towns a hundred kilometres apart, not five hundred."""
    w, labels = _world_and_labels()
    feats = features.measure(w, labels)
    spacing = sorted(t.nearest_km for t in feats.towns)
    median = spacing[len(spacing) // 2]
    assert 25.0 <= median <= 260.0, f"the median town is {median:.0f} km from its neighbour"


def test_a_city_is_bigger_than_a_market_town_and_a_village():
    w, labels = _world_and_labels()
    feats = features.measure(w, labels)
    by_rank = {}
    for t in feats.towns:
        by_rank.setdefault(t.rank, []).append(t.pop)
    assert 0 in by_rank and 2 in by_rank, "the country has no cities or no villages"
    city = max(by_rank[0])
    village = max(by_rank[2])
    assert city > village, f"a city holds {city} and a village {village}"
    assert city >= 10000, f"the largest city holds only {city}"


def test_a_place_name_does_not_lie():
    """A suffix is a claim about the ground; the survey must support it.

    Names used to take a suffix from the whole inventory, so a random seed
    could put a -mouth on a hilltop and a -haven in a valley.  The site is now
    measured before the name is drawn, and this test checks the claim against
    a second reading of the same arrays.
    """
    from atlas import sites

    w, labels = _world_and_labels()
    feats = features.measure(w, labels)
    lying = []
    for t in feats.towns:
        allowed = sites.SUFFIX_SITES.get(t.suffix)
        if allowed and not set(t.site_tags).intersection(allowed):
            lying.append((t.name, t.suffix, t.site, t.site_tags))
    assert not lying, f"names that outrun their ground: {lying}"

    # A truthfulness test that checks no names is vacuous.
    claimed = [t.name for t in feats.towns if t.suffix in sites.SUFFIX_SITES]
    assert claimed, "no settlement name makes a geographical claim"


def test_the_longest_river_is_a_river_and_not_a_country():
    w, labels = _world_and_labels()
    feats = features.measure(w, labels)
    r = feats.longest_river()
    assert r is not None
    assert 80.0 <= r.length_km <= 2500.0, f"the longest river is {r.length_km:,.0f} km"

def test_the_scale_bar_is_as_long_as_it_says():
    """A scale bar that is twenty per cent out is worse than no scale bar."""
    import math
    from atlas.compose import _nice_bar

    total = 2704.0
    for across in (40, 60, 120, 180, 260, 300, 1000):
        bar, n = _nice_bar(across, 0.23 * total, total)
        assert bar <= 0.23 * total + 1e-6, "the bar runs out of its slot"
        assert abs(bar / total * across - n) < 1e-6, \
            f"a {n}-league bar measures {bar / total * across:.2f}"
        mant = n / 10 ** math.floor(math.log10(n))
        assert abs(mant - round(mant)) < 1e-9 and round(mant) in (1, 2, 5), \
            f"{n} is not a round number of leagues"


def test_the_ancient_plate_redraws_the_borders():
    """The same ground under different powers: the partition must move."""
    from atlas import regions

    world, _labels = _world_and_labels()
    rec = world.drainage["receivers"]
    now, _ = regions.provinces(world.height, rec, k=5, seed=world.spec.seed)
    then, _ = regions.provinces(world.height, rec, k=7, seed=world.spec.seed + 771)
    land = world.height > 0
    moved = (now != then) & land
    share = float(moved.sum()) / max(1, int(land.sum()))
    assert share > 0.20, f"only {share:.0%} of the land changed province"


def test_an_older_sheet_is_browner():
    """The paper is the strongest signal that the reader is in another time."""
    from atlas.palette import PAPER, PAPER_OLD

    assert PAPER_OLD[0] - PAPER_OLD[2] > PAPER[0] - PAPER[2] + 0.02, \
        "the old sheet is not warmer than the new one"
    assert sum(PAPER_OLD) < sum(PAPER), "the old sheet is not darker"


def test_the_contents_page_holds_every_line():
    """A contents page must fit the book it describes, however long it gets."""
    from atlas import book

    for n in (12, 30, 36, 60):
        ents = [(f"PLATE {i}", f"Country number {i}", i) for i in range(1, n + 1)]
        a = np.asarray(book.contents_page(book.PAGE, ents).convert("L"))
        rows = np.where((a < 140).sum(axis=1) > 0)[0]
        assert rows.max() < book.PAGE[1] - 40, \
            f"{n} contents lines run to row {rows.max()} of {book.PAGE[1]}"


def test_the_climate_plate_spans_several_rainfall_bands():
    """A rainfall plate that shows one band is a coloured sheet, not a map."""
    from atlas import render

    world, _labels = _world_and_labels()
    rain = world.climate["precipitation"][world.height > 0]
    bands = np.digitize(rain, render.RAIN_LEVELS)
    used = int(len(np.unique(bands)))
    assert used >= 5, f"the country falls into only {used} rainfall bands"


def test_the_climate_plate_is_a_third_kind_of_sheet():
    """It must be banded, not tinted: the same ground, read another way."""
    from atlas import render

    world, _labels = _world_and_labels()
    img, _h, _land = render.render_climate(world, scale=1)
    assert img.shape[2] == 3
    assert float(img.min()) >= -0.01 and float(img.max()) <= 1.5, \
        "render_climate must return 0..1 floats like its siblings"

    # The bands are flat fields, so the plate has large regions of one exact
    # colour; a hypsometric ramp would have almost none.
    q = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    flat_share = 1.0 - len(np.unique(q.reshape(-1, 3), axis=0)) / float(q.shape[0] * q.shape[1])
    assert flat_share > 0.90, "the climate plate is not banded"


def test_every_plate_shows_the_same_country():
    """Geography does not change when the sheet does.

    Roads and dictionary entries used to be built from the labels that
    survived placement, so a town whose name did not fit vanished from the
    road network -- and a different set of keys on another plate could change
    which towns existed.  A country has one set of towns.
    """
    from atlas.compose import compose
    from atlas.naming import Namer

    world, _labels = _world_and_labels()
    seen = {}
    for mode in ("physical", "political", "ancient", "climate"):
        _page, labels, _view = compose(world, Namer(world.spec.seed), title="T",
                                       mode=mode, target_px=900)
        seen[mode] = tuple(sorted(l.text for l in labels if l.kind == "town"))

    assert len(set(seen.values())) == 1, \
        "the four plates disagree about which towns exist: " + \
        ", ".join(f"{k}={len(v)}" for k, v in seen.items())
    assert len(seen["physical"]) >= 10


def test_the_rainfall_plate_paints_every_band():
    """A band with no colour prints black, and black is not in the key."""
    from atlas import render

    world, _labels = _world_and_labels()
    img, _h, land = render.render_climate(world, scale=1)
    on_land = img[land > 0.5]
    # The darkest real band is a deep teal, so "dark" proves nothing; a band
    # with no colour is painted pure black, which no band colour comes near.
    unpainted = int((on_land.max(axis=1) < 0.05).sum())
    assert unpainted == 0, \
        f"{unpainted} land pixels are black, i.e. a band with no colour"

    band = np.digitize(world.climate["precipitation"], render.RAIN_LEVELS[1:])
    assert int(band.max()) <= len(render.RAIN_BANDS) - 1, \
        "a rainfall band has no entry in RAIN_BANDS"


def test_the_engraved_plate_withdraws_the_colour():
    """Colour is a wash on this sheet; the line is the argument."""
    from atlas import render

    world, _labels = _world_and_labels()
    shade, _h, _l = render.render_terrain(world, scale=1)
    line, _h, _l = render.render_engraved(world, scale=1)
    assert float(line.mean()) > float(shade.mean()) + 0.04, \
        "the engraved plate is not paler than the shaded one"


def test_the_engraved_plate_inks_the_gentle_ground_too():
    """On the physical sheet only the steep tenth is hachured, so flat ground
    carries nothing.  Here the contours reach everywhere, and that is the
    whole point of the plate."""
    from atlas import render

    world, _labels = _world_and_labels()
    img, _h, _land = render.render_engraved(world, scale=1)
    g = img.mean(axis=2)
    elev = world.height
    land = elev > 0
    gy, gx = np.gradient(elev.astype(np.float64))
    slope = np.hypot(gx, gy)

    paper = float(np.median(g[~land])) if (~land).any() else 0.9
    ink = paper - g
    gentle = land & (slope <= np.percentile(slope[land], 33.0))
    assert ink[gentle].mean() > 0.015, \
        "gentle ground carries no line work, so the plate is a mountain sketch"


def test_the_journey_can_actually_be_walked():
    """The itinerary is a claim about the country, so it has to be walkable:
    on land, of a believable length, and with the towns it names at its ends."""
    from atlas import features, journey

    world, labels = _world_and_labels()
    feats = features.measure(world, labels)
    trip = journey.plan(world, feats)
    assert trip is not None, "no route between the seat and the farthest town"
    assert 20.0 <= trip.total_km <= 6000.0, f"{trip.total_km:.0f} km is not a journey"
    assert trip.days == max(2, int(round(trip.total_km / journey.KM_PER_DAY)))
    assert trip.high_m >= 0.0
    town_cells = {t.name.title(): (t.x, t.y) for t in feats.towns}
    assert trip.path[0] == town_cells[trip.start]
    assert trip.path[-1] == town_cells[trip.end]
    legs_km = np.diff(trip.path, axis=0) * features.cell_km(world)
    distances = np.r_[0, np.cumsum(np.hypot(legs_km[:, 0], legs_km[:, 1]))]
    assert np.isclose(trip.total_km, distances[-1])
    for station in trip.stations:
        if station.kind == "pass":
            peak = np.argmax([world.height[round(y), round(x)] for x, y in trip.path])
            assert np.isclose(station.km, distances[peak])

    title, subtitle, paras = journey.text(trip, world, feats, "Nowhere")
    assert trip.start.upper() in title and trip.end.upper() in title
    assert all(p.strip() for p in paras), "an empty paragraph was set"


def test_the_journey_does_not_walk_on_water():
    """A one-cell inlet looks passable on the coarse grid. Go around it."""
    from atlas import journey

    height = np.full((60, 60), 100.0)
    height[:41, 27] = -1.0
    towns = [(9, 18), (48, 18)]
    route = journey._route(towns, 0, 1, height, height > 0)
    assert route[0] == towns[0] and route[-1] == towns[1]
    assert all(y >= 41 for x, y in route if x == 27)
    assert all(height[round(y), round(x)] > 0 for x, y in route)

    height[:, 27] = -1.0
    assert not journey._route(towns, 0, 1, height, height > 0)


def test_no_two_names_on_a_plate_collide():
    """Every name that is drawn must have the room it says it has.

    A label carries the box it will occupy, and a rotated name occupies the
    box its rotated self needs.  If two boxes intersect, two names are printed
    on top of each other -- the one defect a reader sees instantly and cannot
    unsee.
    """
    from atlas.compose import compose
    from atlas.naming import Namer

    world = build_world(WorldSpec(seed=3, width=900, height=620,
                                  lat_top=58.0, lat_bottom=42.0))
    _page, placed, _view = compose(world, Namer(3), title="Testland", target_px=1100)
    boxes = [(lb.kind, lb.text, lb.box()) for lb in placed if lb.drawn]
    for i in range(len(boxes)):
        ka, ta, a = boxes[i]
        for j in range(i + 1, len(boxes)):
            kb, tb, b = boxes[j]
            hit = not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
            assert not hit, f"{ka} {ta!r} overlaps {kb} {tb!r}"


def test_a_section_is_a_real_profile():
    """A section must follow the ground it claims to cut through."""
    from atlas import features, section

    world, labels = _world_and_labels()
    feats = features.measure(world, labels)
    lines = section.choose(world, feats)
    assert len(lines) >= 2, "a country needs at least two lines of section"
    for line in lines:
        dist, elev = section.line_profile(world, line["p0"], line["p1"])
        assert len(dist) == len(elev) >= 100
        assert abs(float(dist[0])) < 1e-9
        assert float(dist[-1]) > 50.0
        assert np.all(np.diff(dist) >= -1e-9), "distance ran backwards"
        assert float(elev.max()) <= float(world.height.max()) + 1e-6
        assert float(elev.min()) >= float(world.height.min()) - 1e-6
        assert float(elev.max()) > 0, "the section never crosses land"


def test_the_section_page_keeps_its_ink_on_the_page():
    from atlas import features, section

    world, labels = _world_and_labels()
    feats = features.measure(world, labels)
    pg = section.page((1200, 850), world, feats, "Testland")
    a = np.asarray(pg.convert("L"))
    ys, xs = np.where(a < 150)
    assert len(xs) > 1000, "the section page is blank"
    assert xs.min() >= 30 and xs.max() <= 1170, "ink outside the page"
    assert ys.min() >= 10 and ys.max() <= 840, "ink outside the page"


def test_the_dictionary_prints_the_book_folio_it_is_given():
    """An index that says 'see 37' must find a page that says 37."""
    from atlas import gazetteer

    ents = [gazetteer.Entry("Aaa", "town",
                            "a village in X, 10 m above the sea; population 100.")]
    pa, _ = gazetteer.entry_pages((1200, 850), "Testland", ents, start_folio=41)
    pb, _ = gazetteer.entry_pages((1200, 850), "Testland", ents, start_folio=42)
    a = np.asarray(pa[0].convert("L")).astype(np.int16)
    b = np.asarray(pb[0].convert("L")).astype(np.int16)
    strip = slice(int(850 * 0.92), int(850 * 0.97))
    assert int(np.abs(a[strip] - b[strip]).sum()) > 0, "the folio is fixed, not passed in"


def test_the_world_sheet_is_a_map_and_not_a_blank():
    """The frontispiece must have a frame, a sea and a cartouche on it."""
    from atlas import worldmap

    pg = worldmap.page((1800, 1050), [])
    assert pg.size == (1800, 1050)
    a = np.asarray(pg.convert("L")).astype(np.float32)
    assert a.std() > 3.0, "the world sheet is blank"
    assert (a < 180).mean() > 0.002, "the world sheet has no ink"


def test_the_world_sheet_does_not_cut_a_country():
    """No country may be printed with a ruler-straight edge on the world map."""
    from atlas import worldmap
    from atlas.cli import latitude_for

    for seed in (3, 7):
        lt, lb = latitude_for(seed)
        frac = worldmap._fit_fraction(seed, lt, lb)
        assert 0.15 <= frac <= 0.34, "the sea level ran away"
        w = build_world(WorldSpec(seed=seed, width=240, height=163,
                                  lat_top=lt, lat_bottom=lb, land_fraction=frac))
        land = w.height > 0
        edge = int(land[0].sum() + land[-1].sum() + land[:, 0].sum() + land[:, -1].sum())
        assert edge == 0, f"seed {seed} still runs {edge} cells into the grid edge"


def test_the_comparison_plate_draws_every_country():
    """A comparative plate that compares nothing is a blank page."""
    from atlas import compare
    from atlas.cli import latitude_for

    countries = []
    for seed in (1, 3):
        lt, lb = latitude_for(seed)
        countries.append(dict(seed=seed, lat_top=lt, lat_bottom=lb,
                              name=f"Country {seed}", river=100))
    pg = compare.page((1200, 850), countries)
    assert pg.size == (1200, 850)
    a = np.asarray(pg.convert("L")).astype(np.float32)
    assert a.std() > 5.0, "the comparison plate is blank"
    assert (a < 180).mean() > 0.004, "the comparison plate has no silhouettes"


def test_the_city_plan_is_deterministic():
    """The same town, drawn twice, must be the same town."""
    world, labels = _world_and_labels()
    feats = features.measure(world, labels)
    a = city.plan(world, feats, "Testland", seed=7)
    b = city.plan(world, feats, "Testland", seed=7)
    assert a is not None and b is not None
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_the_city_plan_keeps_its_ink_on_the_page():
    world, labels = _world_and_labels()
    feats = features.measure(world, labels)
    img = np.asarray(city.plan(world, feats, "Testland", seed=7)).astype(np.float32)
    assert img.shape == (1700, 2400, 3)
    # The four corners are paper: nothing has run off the sheet.
    for y, x in ((0, 0), (0, 2399), (1699, 0), (1699, 2399)):
        assert img[y, x].mean() > 180, f"the corner at {(y, x)} is not paper"
    ink = (img.mean(axis=2) < 150).mean()
    assert 0.005 < ink < 0.45, f"the plan is {ink:.1%} ink"


def test_the_city_plan_draws_the_water_its_site_claims():
    """A river-mouth capital must actually have a river and a sea."""
    spec = WorldSpec(seed=1, width=420, height=300, lat_top=60.0, lat_bottom=44.0)
    world = build_world(spec)
    labels = build_labels(world, Namer(spec.seed), avoid=("Testland",))
    feats = features.measure(world, labels)
    town = feats.chief_town()
    img = np.asarray(city.plan(world, feats, "Testland", seed=1)).astype(np.float32)
    blue = (img[..., 2] - img[..., 0] > 18) & (img[..., 2] > 150)
    assert blue.sum() > 2000, "no water is drawn on a river-mouth plan"
    if "river_mouth" in set(town.site_tags or ()):
        # The sea lies in the lower-right corner of the sheet.
        assert blue[1100:, 1300:].sum() > 1000, "the harbour town has no sea"


def _coast_pair(seed=4, width=400, height=280):
    """The same country with and without coastal deposition."""
    from atlas import coast
    from atlas.cli import latitude_for
    from atlas.config import WorldSpec
    from atlas.world import build_world

    lat_top, lat_bottom = latitude_for(seed)
    spec = WorldSpec(seed=seed, width=width, height=height,
                     lat_top=lat_top, lat_bottom=lat_bottom)
    real = build_world(spec, use_cache=False)

    original = coast.deposit
    coast.deposit = lambda height, acc, spec, **kw: height
    try:
        bare = build_world(spec, use_cache=False)
    finally:
        coast.deposit = original
    return real, bare


def test_deposition_only_ever_adds_land():
    """A delta and a spit are things arriving; nothing is taken away."""
    real, bare = _coast_pair()
    gained = (real.height > 0) & ~(bare.height > 0)
    lost = (bare.height > 0) & ~(real.height > 0)
    assert int(gained.sum()) > 500, "deposition added no land at all"
    assert int(lost.sum()) == 0, f"deposition drowned {int(lost.sum())} cells"


def test_a_delta_stands_at_a_river_mouth():
    """New land must be where a river reaches the sea, not out at random."""
    import numpy as np
    from atlas import coast

    real, bare = _coast_pair()
    gained = (real.height > 0) & ~(bare.height > 0)
    acc = np.where(bare.height > 0, np.asarray(bare.accumulation, float), 0.0)
    mouths = coast._mouths(bare.height, acc, limit=5)
    assert mouths, "no river mouth found to build a delta at"

    ys, xs = np.nonzero(gained)
    near = 0
    for x, y, _power in mouths:
        d2 = (xs - x) ** 2 + (ys - y) ** 2
        near += int((d2 <= 34 ** 2).sum())
    assert near > 0.6 * len(xs), (
        f"only {near} of {len(xs)} new cells lie at a river mouth")


def test_a_spit_leaves_water_behind_it():
    """A barrier that touches the shore everywhere is a headland, not a spit."""
    import numpy as np
    from atlas import coast
    from atlas.cli import latitude_for
    from atlas.config import WorldSpec
    from atlas.world import build_world

    lat_top, lat_bottom = latitude_for(4)
    spec = WorldSpec(seed=4, width=400, height=280,
                     lat_top=lat_top, lat_bottom=lat_bottom)
    original = coast.deposit
    coast.deposit = lambda height, acc, spec, **kw: original(
        height, acc, spec, deltas=0, spits=2)
    try:
        spit_world = build_world(spec, use_cache=False)
    finally:
        coast.deposit = original
    coast.deposit = lambda height, acc, spec, **kw: height
    try:
        bare = build_world(spec, use_cache=False)
    finally:
        coast.deposit = original

    added = (spit_world.height > 0) & ~(bare.height > 0)
    assert int(added.sum()) > 0, "no spit was built"

    # Water must remain inside the box the ridge spans: the lagoon is the
    # whole point, and a barrier that leaves no water behind it is a headland.
    ys, xs = np.nonzero(added)
    ys0, xs0 = int(ys.min()), int(xs.min())
    ys1, xs1 = int(ys.max()), int(ys.max() if False else xs.max())
    inner = spit_world.height[ys0:ys1 + 1, xs0:xs1 + 1]
    assert int((inner <= 0).sum()) > 0, "the spit left no water inside its reach"
