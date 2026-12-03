"""Assembling the sheet: relief, borders, roads, grid, names, and title."""

from __future__ import annotations

import copy
import math

import numpy as np
from PIL import Image, ImageDraw

from . import decor, layout, regions, render, roads as roadmod, trade
from .labels import build_labels, avoid
from .naming import Namer, roman
from .climate import BIOMES
from .palette import INK, INK_SOFT, INK_WATER, PAPER, PAPER_OLD, HYPSOMETRIC

# kind -> (font face, point size as a fraction of the sheet width, tracking as
# a fraction of the point size).  Sizing type against the sheet rather than
# against the terrain grid is what keeps a 3000-px plate and a 1500-px preview
# looking like the same map.
STYLES = {
    "region": ("antiqua-bold", 0.0165, 0.22),
    "water": ("antiqua-italic", 0.0165, 0.12),
    "range": ("antiqua", 0.0115, 0.18),
    "river": ("antiqua-italic", 0.0095, 0.00),
    "town": ("serif", 0.0108, 0.00),
}


def _nice_step(span: float, target: float = 5.0) -> float:
    """The coarsest round step that still gives about ``target`` grid lines."""
    for step in (20.0, 10.0, 5.0, 2.0, 1.0, 0.5):
        if span / step >= target - 0.5:
            return step
    return 0.5


def _nice_bar(leagues_across: float, avail_px: float, total_px: float):
    """A scale bar whose length matches the number printed beneath it.

    The old version drew a fixed-width bar and rounded the label to the
    nearest fifty leagues, so a bar could be twenty per cent longer than the
    distance it claimed to show -- the one error a scale bar must never make.
    Here the number is chosen first and the bar is cut to fit it.
    """
    if leagues_across <= 0 or avail_px <= 0:
        return total_px * 0.20, 50
    target = leagues_across * (avail_px / total_px)
    mag = 10.0 ** math.floor(math.log10(max(target, 1.0)))
    for m in (5.0, 2.0, 1.0):
        if m * mag <= target:
            count = m * mag
            break
    else:
        count = mag
    count = int(round(count))
    return total_px * (count / leagues_across), count


def _soundings(depth, count=24, rng=None):
    """Depth figures in the sea: the oldest way to make water look measured."""
    rng = rng or np.random.default_rng(0)
    hh, ww = depth.shape
    ys, xs = np.where((depth > 15) & (depth < 520))
    if len(ys) == 0:
        return []
    pick = rng.choice(len(ys), size=min(count * 8, len(ys)), replace=False)
    out = []
    min_d = (min(hh, ww) * 0.075) ** 2
    for i in pick:
        y, x = int(ys[i]), int(xs[i])
        if any((x - px) ** 2 + (y - py) ** 2 < min_d for px, py, _ in out):
            continue
        out.append((x, y, int(depth[y, x])))
        if len(out) >= count:
            break
    return out


def _measure(draw, text, fnt, tracking):
    w = sum(draw.textlength(ch, font=fnt) for ch in text) + tracking * max(0, len(text) - 1)
    return w, fnt.size * 1.35


def _star(draw, x, y, r, fill):
    """A five-pointed star: the mark a period plate uses for a capital."""
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.42
        pts.append((x + rr * math.cos(a), y + rr * math.sin(a)))
    draw.polygon(pts, fill=fill)


def _furniture_slots():
    """What has to be printed on the map, in the order it gets to choose.

    The cartouche goes first because it is the one piece that cannot be
    squeezed into a gap: it needs a lake of open water.  The scale bar goes
    last and is the most willing to sit against the frame.
    """
    return [
        layout.Slot("cartouche", 0.315, 0.130,
                    bias=[(0.27, 0.155), (0.73, 0.155), (0.27, 0.80)],
                    bias_gain=0.50, sigma=0.24),
        layout.Slot("elevation", 0.148, 0.185,
                    bias=[(0.855, 0.72), (0.145, 0.72)],
                    bias_gain=0.45, sigma=0.26),
        layout.Slot("biome", 0.148, 0.215,
                    bias=[(0.855, 0.455), (0.145, 0.455)],
                    bias_gain=0.30, sigma=0.28,
                    after=("elevation", -0.225)),
        layout.Slot("compass", 0.115, 0.115,
                    bias=[(0.86, 0.145), (0.14, 0.145), (0.86, 0.85)],
                    bias_gain=0.40, sigma=0.20),
        layout.Slot("scale", 0.230, 0.052,
                    bias=[(0.17, 0.925), (0.83, 0.925)],
                    bias_gain=0.50, sigma=0.24, min_open=0.55),
    ]


def _engraved_slots():
    """A line plate keeps the same furniture as the physical one, minus the
    biome key: there is no colour on the sheet for a key to explain."""
    return [
        layout.Slot("cartouche", 0.315, 0.130, bias=((0.03, 0.02), (0.97, 0.02), (0.03, 0.98)),
                    bias_gain=1.5, sigma=0.42, shrink=0.86, min_scale=0.62),
        layout.Slot("elevation", 0.148, 0.185, bias=((0.97, 0.98), (0.03, 0.98)),
                    bias_gain=1.1, sigma=0.30, shrink=0.86, min_scale=0.62, min_open=0.55),
        layout.Slot("compass", 0.115, 0.115, bias=((0.03, 0.03), (0.97, 0.03),
                                                    (0.03, 0.97), (0.97, 0.97)),
                    bias_gain=0.8, sigma=0.26, shrink=0.90, min_scale=0.70),
        layout.Slot("scale", 0.230, 0.052, bias=((0.50, 0.98),), bias_gain=1.0,
                    sigma=0.34, shrink=0.88, min_scale=0.60, min_open=0.55),
    ]


def _climate_slots():
    """A thematic sheet needs one key and one only: the rainfall bands."""
    return [
        layout.Slot("cartouche", 0.315, 0.130,
                    bias=((0.16, 0.10), (0.84, 0.10), (0.16, 0.86)),
                    bias_gain=0.55, sigma=0.20, shrink=0.82, min_scale=0.55),
        layout.Slot("rain", 0.185, 0.290,
                    bias=((0.10, 0.55), (0.90, 0.55), (0.10, 0.86)),
                    bias_gain=0.60, sigma=0.22, shrink=0.85, min_scale=0.60,
                    min_open=0.55),
        layout.Slot("compass", 0.115, 0.115,
                    bias=((0.12, 0.12), (0.88, 0.12), (0.12, 0.88), (0.88, 0.88)),
                    bias_gain=0.50, sigma=0.16, shrink=0.85, min_scale=0.55),
        layout.Slot("scale", 0.230, 0.052,
                    bias=((0.50, 0.95),), bias_gain=0.45, sigma=0.30,
                    shrink=0.90, min_scale=0.70, min_open=0.55),
    ]


def _political_slots():
    return [
        layout.Slot("cartouche", 0.315, 0.130,
                    bias=[(0.27, 0.155), (0.73, 0.155), (0.27, 0.80)],
                    bias_gain=0.50, sigma=0.24),
        layout.Slot("provinces", 0.205, 0.250,
                    bias=[(0.845, 0.60), (0.155, 0.60)],
                    bias_gain=0.45, sigma=0.26, min_open=0.72),
        layout.Slot("compass", 0.115, 0.115,
                    bias=[(0.86, 0.145), (0.14, 0.145), (0.86, 0.85)],
                    bias_gain=0.40, sigma=0.20),
        layout.Slot("scale", 0.230, 0.052,
                    bias=[(0.17, 0.925), (0.83, 0.925)],
                    bias_gain=0.50, sigma=0.24, min_open=0.55),
    ]


def _trade_footer(draw, box, margin, ink, scale_width, leagues, flows):
    x0, _, x1, y1 = box
    y = y1 + margin * 0.78
    size = max(8, round(margin * 0.16))
    face = decor.font("serif", size)
    cursor = x0
    heading = "Simulated trade" if any(flows) else "No connected overland trade"
    draw.text((cursor, y), heading, font=face, fill=ink, anchor="lm")
    cursor += draw.textlength(heading, font=face) + size * 1.5
    if any(flows):
        for _, colour, width, name in trade.BANDS:
            swatch = tuple(round(channel * 255) for channel in colour)
            draw.line([(cursor, y), (cursor + size * 1.7, y)], fill=swatch,
                      width=max(1, round(width * size / 10)))
            cursor += size * 2.1
            draw.text((cursor, y), name, font=face, fill=ink, anchor="lm")
            cursor += draw.textlength(name, font=face) + size * 1.4

    label = f"{leagues} leagues"
    end = x1 - draw.textlength(label, font=face) - size * 0.6
    draw.line([(end - scale_width, y), (end, y)], fill=ink, width=1)
    for x in (end - scale_width, end):
        draw.line([(x, y - size * 0.23), (x, y + size * 0.23)], fill=ink, width=1)
    draw.text((x1, y), label, font=face, fill=ink, anchor="rm")


def compose(world, namer: Namer, scale=None, margin_frac=0.10, title=None, subtitle=None,
            plate=None, framing=True, target_px=2600, mode="physical", *, paper_cache=None):
    """Render one world onto a finished sheet.

    Returns (page, placed labels, view).  The view is the cropped world the
    labels were laid out on, and it is the one the text must describe: label
    coordinates are frame coordinates, so measuring them against the uncropped
    grid silently reports the wrong river, the wrong province, the wrong peak.
    """
    spec = world.spec

    if framing:
        fr = layout.choose_frame(world.height > 0)
        view = world.cropped(fr)
    else:
        fr = layout.Frame(0, 0, spec.width, spec.height)
        view = world

    vspec = view.spec
    s = int(scale) if scale else layout.fit_scale(fr, target_px)
    land = view.height > 0

    prov = getattr(view, "provinces", None)

    # The ancient plate is the same ground under different powers.  The
    # borders are redrawn from a different partition of the same watersheds,
    # so the country is recognisable and the map is not: a reader can lay the
    # two sheets side by side and see what changed hands.
    tints = None
    # The provinces a town belongs to decide which language named it.  On the
    # ancient sheet the provinces are redrawn, but the towns are the same
    # towns: a village does not change its name because a border moved.
    name_prov = getattr(view, "provinces", None)
    if mode == "ancient":
        alt, _mouths = regions.provinces(view.height, view.drainage["receivers"],
                                         k=min(9, int(vspec.provinces) + 2),
                                         seed=int(vspec.seed) + 771)
        view = copy.copy(view)
        view.provinces = alt
        prov = alt
        tints = render.ANCIENT_TINTS

    # A sheet a century older has browned.  The paper is the strongest signal
    # that the reader is looking at another time, not another country.
    paper_c = PAPER_OLD if mode == "ancient" else PAPER

    if mode in ("political", "ancient"):
        img, h, land_m = render.render_political(view, scale=s, tints=tints,
                                                 base_colour=paper_c)
        # A whisper of hachure under the wash.  Without it the provinces read
        # as flat polygons laid on a drawing; with it the country looks
        # engraved first and coloured afterwards, which is the right order.
        img = render.draw_hachures(img, view, scale=s, alpha=0.15)
        img = render.draw_lakes(img, view, scale=s, colour=(0.42, 0.56, 0.64), alpha=0.30)
        img = render.draw_rivers(img, view, scale=s, alpha=0.55)
        img = render.draw_coastline(img, land_m, scale=s, strength=1.0)
        img = render.draw_borders(img, prov, land, scale=s, weight=1, alpha=0.52,
                                  dash=0, colour=(0.40, 0.28, 0.22))
    elif mode == "engraved":
        img, h, land_m = render.render_engraved(view, scale=s)
        img = render.draw_lakes(img, view, scale=s, alpha=0.45)
        img = render.draw_rivers(img, view, scale=s, alpha=0.62)
        img = render.draw_coastline(img, land_m, scale=s)
    elif mode == "climate":
        img, h, land_m = render.render_climate(view, scale=s, base_colour=paper_c)
        # The bands carry the argument; the rivers and the coast only say
        # where the argument is.  Anything louder than that competes with the
        # isohyets and the plate stops being readable as numbers.
        img = render.draw_lakes(img, view, scale=s, colour=(0.42, 0.56, 0.64), alpha=0.45)
        img = render.draw_rivers(img, view, scale=s, alpha=0.42)
        img = render.draw_coastline(img, land_m, scale=s, strength=1.0)
    elif mode == "trade":
        img, h, land_m = render.render_political(view, scale=s, tint=0.20, relief=0.10)
        img = render.draw_lakes(img, view, scale=s, alpha=0.35)
        img = render.draw_rivers(img, view, scale=s, alpha=0.40)
        img = render.draw_coastline(img, land_m, scale=s)
    else:
        img, h, land_m = render.render_terrain(view, scale=s)
        img = render.draw_hachures(img, view, scale=s)
        # No political limits here: on a physical sheet they read as hatching
        # along every ridge.  The political plate is where they belong.
        img = render.draw_lakes(img, view, scale=s)
        img = render.draw_rivers(img, view, scale=s, alpha=0.66)
        img = render.draw_coastline(img, land_m, scale=s)

    hh, ww = view.height.shape
    RW, RH = ww * s, hh * s
    M = max(28, int(RH * margin_frac))
    PW, PH = RW + 2 * M, RH + 2 * M

    page = Image.new("RGB", (PW, PH), tuple(int(c * 255) for c in paper_c))
    draw = ImageDraw.Draw(page)

    ink = tuple(int(c * 255) for c in INK)
    ink_soft = tuple(int(c * 255) for c in INK_SOFT)
    ink_water = tuple(int(c * 255) for c in INK_WATER)
    paper_rgb = tuple(int(c * 255) for c in paper_c)
    box = (M, M, M + RW, M + RH)

    # --- furniture, placed before the names so the names can dodge it -----
    open_field = layout.openness(land)
    if mode in ("political", "ancient"):
        slots = _political_slots()
    elif mode == "climate":
        slots = _climate_slots()
    elif mode == "trade":
        slots = [slot for slot in _climate_slots() if slot.key in ("cartouche", "compass")]
    elif mode == "engraved":
        slots = _engraved_slots()
    else:
        slots = _furniture_slots()
    spots = layout.place(slots,
                         open_field)

    def to_page(b):
        return (M + b[0] * RW, M + b[1] * RH, M + b[2] * RW, M + b[3] * RH)

    def to_cell(b):
        return ((b[0] * RW) / s, (b[1] * RH) / s, (b[2] * RW) / s, (b[3] * RH) / s)

    cart_box = to_page(spots["cartouche"]) if "cartouche" in spots else None
    elev_box = to_page(spots["elevation"]) if "elevation" in spots else None
    biome_box = to_page(spots["biome"]) if "biome" in spots else None
    comp_box = to_page(spots["compass"]) if "compass" in spots else None
    scale_box = to_page(spots["scale"]) if "scale" in spots else None
    prov_box = to_page(spots["provinces"]) if "provinces" in spots else None

    obstacles = [to_cell(spots[k]) for k in ("cartouche", "elevation", "biome",
                                             "provinces", "compass", "scale", "rain")
                 if k in spots]

    name = title or namer.title(namer.cultures[0])
    if subtitle:
        sub = subtitle
    elif mode == "political":
        sub = f"shewing the political divisions, MDCCC{roman(1 + spec.seed % 9)}"
    elif mode == "ancient":
        sub = f"shewing the ancient divisions in the year MDCC{roman(1 + spec.seed % 9)}"
    elif mode == "climate":
        # The physical and political sheets are dated in the first decade of
        # the century; a sheet of isotherms cannot be.  Humboldt drew the first
        # isothermal world map in 1817, so this one is dated after him.
        sub = f"shewing the annual rainfall, with the isotherms, MDCCCXXX{roman(1 + spec.seed % 9)}"
    elif mode == "trade":
        sub = "a survey of the overland trade between towns and ports"
    else:
        sub = f"surveyed in the year {roman(1800 + (spec.seed % 99))}"

    # --- names ----------------------------------------------------------
    labels = build_labels(view, namer, avoid=(name,), name_prov=name_prov)
    for lb in labels:
        face, frac, track_f = STYLES[lb.kind]
        px = max(10, int(frac * RW))
        f = decor.font(face, px)
        lb.tracking = px * track_f
        wpx, hpx = _measure(draw, lb.text, f, lb.tracking)
        lb.w, lb.h = wpx / s, hpx / s

    # Older powers, older names.  The towns keep theirs -- a town called
    # Achmouth in 1703 is Achmouth in 1803 -- but the provinces are renamed
    # from a second culture, because a province is a government and the
    # government is what changed.
    if mode == "ancient":
        old = Namer(int(vspec.seed) + 771)
        for lb in labels:
            if lb.kind == "region":
                lb.text = old.place(namer.cultures[lb.culture % len(namer.cultures)],
                                    "region").upper()
                f = decor.font(STYLES["region"][0], max(10, int(STYLES["region"][1] * RW)))
                lb.w, lb.h = (v / s for v in _measure(draw, lb.text, f, lb.tracking))

    # --- seats of government --------------------------------------------
    # A political plate that marks every town alike says nothing about where
    # the country is governed.  One town per province is promoted to its seat:
    # the one nearest the province's own name, which is already sited near the
    # middle of the province.
    #
    # This happens BEFORE the names are placed, because a seat is set in bold
    # and a bold name is wider than the regular one it was measured as.  A
    # promotion after placement silently widened a box that had already been
    # promised to a neighbour.
    prov_grid = getattr(view, "provinces", None)
    if prov_grid is not None:
        seats = {}
        for lb in labels:
            if lb.kind != "region" or lb.prov < 0:
                continue
            best, best_key = None, (9, 1e18)
            for t in labels:
                if t.kind != "town":
                    continue
                ty, tx = int(t.y), int(t.x)
                if not (0 <= ty < hh and 0 <= tx < ww):
                    continue
                if int(prov_grid[ty, tx]) != lb.prov:
                    continue
                d = (t.x - lb.x) ** 2 + (t.y - lb.y) ** 2
                key = (t.rank, d)
                if key < best_key:
                    best, best_key = t, key
            if best is not None:
                seats[lb.prov] = best
        bold = decor.font("serif-bold", max(10, int(STYLES["town"][1] * RW)))
        for t in seats.values():
            t.capital = True
            t.w, t.h = (v / s for v in _measure(draw, t.text, bold, t.tracking))

    # --- roads -----------------------------------------------------------
    # From every town in the country, not from the ones whose names fitted.
    # A road that appears or vanishes because a label was dropped is not a
    # road, it is a rendering artefact -- and the dictionary would inherit it.
    sett = [lb for lb in labels if lb.kind == "town"]
    label_candidates = labels
    if mode == "trade":
        segments, flows, hubs = trade.plan(view, sett)
        sett = [lb for i, lb in enumerate(sett) if i in hubs]
        label_candidates = [lb for lb in labels if lb.kind in ("region", "water")] + sett
        groups = [[] for _ in trade.BANDS]
        for edge, flow in zip(segments, flows):
            if flow:
                cls = max(i for i, (floor, *_style) in enumerate(trade.BANDS) if flow >= floor)
                groups[cls].append(edge.path)
        for paths, (_, colour, width, _name) in zip(groups, trade.BANDS):
            img = render.draw_roads(img, paths, scale=s, colour=colour, width=width, alpha=0.90)
    else:
        towns = [(lb.x, lb.y) for lb in sett]
        paths = roadmod.build_roads(towns, view.height, land)
        img = render.draw_roads(img, [roadmod.smooth(p, window=7) for p in paths], scale=s)

    placed = avoid(label_candidates, ww, hh, obstacles)

    img = render.finish_paper(img, view, scale=s, base_colour=paper_c, fields_cache=paper_cache)
    page.paste(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)), (M, M))

    # --- rhumb lines -----------------------------------------------------
    water = Image.new("L", page.size, 0)
    water.paste(Image.fromarray(((view.height <= 0) * 255).astype(np.uint8))
                .resize((ww * s, hh * s), Image.NEAREST), (M, M))
    if comp_box and mode != "trade":
        page = decor.draw_rhumbs(
            page, ((comp_box[0] + comp_box[2]) / 2, (comp_box[1] + comp_box[3]) / 2),
            box, water, ink_soft, alpha=0.22, count=16)
        draw = ImageDraw.Draw(page)

    halo = max(1, int(s * 0.8))

    # Every settlement gets its mark, whether or not its name survived the
    # placement.  A dot is a place, and a place does not stop existing because
    # there was no room to write beside it -- which also means a sheet crowded
    # enough to lose a name still shows the village.
    for lb in sett:
        x = M + lb.x * s
        y = M + lb.y * s
        face, frac, _ = STYLES["town"]
        boost = {0: 1.14, 1: 1.00, 2: 0.92, 3: 0.78}.get(lb.rank, 1.0)
        f = decor.font("serif-bold" if lb.capital else "serif",
                       max(9, int(frac * RW * boost)))
        if lb.capital:
            _star(draw, x, y, max(4.0, f.size * 0.40), ink)
        elif lb.rank == 1:
            r = max(3.0, f.size * 0.21)
            draw.ellipse([x - r, y - r, x + r, y + r], outline=ink,
                         width=max(1, int(round(f.size * 0.07))))
            draw.ellipse([x - r * 0.34, y - r * 0.34,
                          x + r * 0.34, y + r * 0.34], fill=ink)
        elif lb.rank == 3:
            r = max(1.5, f.size * 0.11)
            draw.ellipse([x - r, y - r, x + r, y + r], fill=ink)
        else:
            r = max(2, int(f.size * 0.14))
            draw.ellipse([x - r, y - r, x + r, y + r], fill=ink)

    for lb in placed:
        x = M + lb.x * s
        y = M + lb.y * s
        face, frac, _ = STYLES[lb.kind]
        f = decor.font(face, max(10, int(frac * RW)))
        if lb.kind == "town":
            boost = {0: 1.14, 1: 1.00, 2: 0.92, 3: 0.78}.get(lb.rank, 1.0)
            f = decor.font("serif-bold" if lb.capital else "serif",
                           max(9, int(frac * RW * boost)))
            r = max(4.0, f.size * 0.40) if lb.capital else (
                max(3.0, f.size * 0.21) if lb.rank == 1
                else max(2, int(f.size * 0.14)))
            gap = max(r * 2.4, f.size * 0.52)
            px, py = x + lb.ox * s, y + lb.oy * s
            if lb.ox or lb.oy:
                draw.line([(x, y), (px, py)], fill=ink_soft, width=1)
            tx = px - gap - lb.w * s if lb.flip else px + gap
            decor.tracked_text(draw, (tx, py), lb.text, f, ink,
                               anchor_center=False, stroke_width=halo,
                               stroke_fill=paper_rgb)
        elif lb.kind == "river" and abs(lb.angle) > 8:
            decor.rotated_text(page, lb.text, (x, y), f, ink_water, lb.angle,
                               stroke_width=halo, stroke_fill=paper_rgb)
        else:
            fill = ink_water if lb.kind in ("water", "river") else ink_soft
            # A range name is the one label set over hillshade and hachures
            # both, so it gets one extra pixel of halo -- not more: a halo
            # wider than the letter's stem reads as a pale letter with a dark
            # edge, which is the opposite of what a name should look like.
            stroke = halo + 1 if lb.kind == "range" else halo
            decor.tracked_text(draw, (x, y), lb.text, f, fill,
                               tracking=lb.tracking, stroke_width=stroke,
                               stroke_fill=paper_rgb)

    # --- soundings -------------------------------------------------------
    depth = np.maximum(-view.height, 0.0)
    rng = np.random.default_rng(spec.seed * 17 + 5)
    fs = decor.font("antiqua-italic", max(11, int(RW * 0.0050)))
    if mode != "trade":
        for sx, sy, val in _soundings(depth, count=44, rng=rng):
            px, py = M + sx * s, M + sy * s
            draw.text((px, py), str(val), font=fs,
                      fill=tuple(int(c * 255) for c in INK_WATER), anchor="mm")

    # --- the rest of the furniture --------------------------------------
    lon_span = (vspec.lat_top - vspec.lat_bottom) * (ww / hh)
    lon_left = vspec.lon_left
    step = _nice_step(lon_span, target=5.0)

    page = decor.draw_graticule(page, box, vspec.lat_top, vspec.lat_bottom, lon_left,
                                lon_left + lon_span, ink, step=step, alpha=0.11)
    draw = ImageDraw.Draw(page)
    decor.draw_frame(draw, box, M, ink, paper_rgb, vspec.lat_top, vspec.lat_bottom,
                        lon_left, lon_left + lon_span, step=step)
    decor.draw_graticule_labels(draw, box, M, vspec.lat_top, vspec.lat_bottom,
                                lon_left, lon_left + lon_span, ink_soft, step=step,
                                size=max(11, int(M * 0.16)))

    if plate:
        fp = decor.font("antiqua-bold", max(10, int(M * 0.19)))
        draw.text((PW - M * 0.70, M * 0.14), plate, font=fp, fill=ink_soft, anchor="ra")

    if cart_box:
        decor.draw_cartouche(draw, cart_box, name, sub, ink, paper_rgb,
                             title_size=max(18, int((cart_box[3] - cart_box[1]) * 0.26)),
                             sub_size=max(10, int((cart_box[3] - cart_box[1]) * 0.13)))
    if comp_box:
        cx = (comp_box[0] + comp_box[2]) / 2
        cy = (comp_box[1] + comp_box[3]) / 2
        r = 0.5 * min(comp_box[2] - comp_box[0], comp_box[3] - comp_box[1]) * 0.92
        decor.draw_compass(draw, cx, cy, r, INK, PAPER)

    mid_lat = 0.5 * (vspec.lat_top + vspec.lat_bottom)
    km_across = lon_span * 111.0 * math.cos(math.radians(mid_lat))
    leagues_across = km_across / 5.56
    avail = (scale_box[2] - scale_box[0]) if scale_box else RW * 0.20
    bar_w, leagues_shown = _nice_bar(leagues_across, avail, RW)
    bar_x = scale_box[0] if scale_box else M + RW * 0.05
    bar_y = scale_box[1] if scale_box else M + RH * 0.955
    bar_h = max(7, int(M * 0.10))
    if mode == "trade":
        _trade_footer(draw, box, M, ink, bar_w, leagues_shown, flows)
    else:
        decor.draw_scale_bar(draw, bar_x, bar_y + bar_h * 1.6, bar_w, ink, paper_rgb,
                             units=f"leagues ({leagues_shown})", segments=4, height=bar_h)

    if elev_box:
        entries = []
        for i in range(0, len(HYPSOMETRIC) - 1, 2):
            lo = int(HYPSOMETRIC[i][0])
            hi = int(HYPSOMETRIC[min(i + 2, len(HYPSOMETRIC) - 1)][0])
            entries.append((HYPSOMETRIC[i][1], f"{lo}–{hi} m"))
        decor.draw_legend(draw, elev_box, entries[:5], ink, paper_rgb,
                          size=max(10, int(M * 0.14)))

    biome = view.biome
    rain_box = to_page(spots["rain"]) if "rain" in spots else None
    if mode == "climate" and rain_box:
        levels = render.RAIN_LEVELS
        legend_rows = []
        for i, colour in enumerate(render.RAIN_BANDS):
            lo = int(levels[i])
            hi = int(levels[i + 1]) if i + 1 < len(levels) else None
            legend_rows.append((colour, f"{lo}-{hi}" if hi is not None else f"over {lo}"))
        decor.draw_legend(draw, rain_box, legend_rows, ink, paper_rgb,
                          title="RAINFALL, MM", size=max(9, int(M * 0.100)))

    if biome is not None and biome_box and mode != "climate":
        present = []
        for k, (bname, colour) in BIOMES.items():
            frac = float((biome == k).mean())
            if frac > 0.008:
                present.append((frac, colour, bname))
        present.sort(key=lambda t: -t[0])
        if present:
            decor.draw_legend(draw, biome_box, [(c, n) for _f, c, n in present[:6]],
                              ink, paper_rgb, title="BIOMES",
                              size=max(9, int(M * 0.115)))

    if mode in ("political", "ancient") and prov_box:
        entries = [(render.province_swatch(lb.prov, tints=tints), lb.text)
                   for lb in placed if lb.kind == "region" and lb.prov >= 0]
        entries.sort(key=lambda e: e[1])
        if entries:
            decor.draw_legend(draw, prov_box, entries[:8], ink, paper_rgb,
                              title="PROVINCES", size=max(9, int(M * 0.105)))

    # The whole country, not just the names that fitted on this sheet: the
    # caller measures the geography, and geography does not change when a
    # label is dropped or when this plate carries a different set of keys.
    page.info["map_box"] = box
    return page, labels, view
