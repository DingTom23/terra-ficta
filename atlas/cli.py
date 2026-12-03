"""Command line: one seed in, one sheet out; many seeds in, one book out."""

from __future__ import annotations

import argparse
import html
import json
import os

import numpy as np
import sys
import time
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote

from .config import WorldSpec
from .world import build_world
from .naming import Namer, roman
from .compose import compose
from . import book, city, compare, features, gazetteer, journey, section, web, worldmap

COLOPHON = [
    "Every plate in this book was computed, not drawn.  A single integer is "
    "expanded into a height field by fractal noise; water is routed downhill "
    "across that field; valleys are cut along the drainage; climate is derived "
    "from latitude and altitude; provinces are grown from watersheds; and the "
    "names are coined from a phonology invented for each province.",
    "The same integer always produces the same country.  There is no other copy "
    "of it anywhere, and no one has been there.",
    "Composed with Pillow and numpy.  Set in EB Garamond and Gentium Book Plus.",
]

# The first mode is the country's reference sheet. The remaining modes
# share its geographic frame and are drawn only when requested.
PLATE_MODES = {
    "physical": ("Terrain", "", ""),
    "political": ("Provinces", "pol", "Provincial boundaries and seats of government."),
    "ancient": ("Ancient borders", "anc", "The country's earlier provincial divisions."),
    "climate": ("Climate", "cli", "Annual rainfall and temperature."),
    "engraved": ("Engraved", "eng", "Relief drawn with contours and hachures."),
    "trade": ("Trade routes", "trd", "Relative overland traffic between trading towns and ports."),
}


def latitude_for(seed: int) -> tuple[float, float]:
    """Where this country lies, north edge to south edge.

    Six countries all sitting between 12 and 58 degrees north would be six
    drawings of the same place, so the band moves from seed to seed.

    The span is deliberately modest.  At forty-six degrees of latitude the
    country was five thousand kilometres across -- Russia -- while the sheet
    labelled two dozen towns, and the gazetteer had to say that the nearest
    neighbour of a market town was five hundred kilometres away.  Sixteen
    degrees makes a European kingdom of about seventeen hundred kilometres,
    which is the scale the rest of the book was always describing.
    """
    rng = np.random.default_rng(seed + 991)
    top = float(rng.uniform(44.0, 72.0))
    return top, top - 16.0


def render_sheet(seed: int, width: int = 1400, height: int = 950, scale: int = 0,
                 title: str | None = None, plate: str | None = None,
                 mode: str = "physical", verbose: bool = True):
    started = time.perf_counter()
    world = _world_for_seed(seed, width, height)
    return _render_world_sheet(world, scale, title, plate, mode, verbose=verbose, started=started)


def _world_for_seed(seed, width, height):
    lat_top, lat_bottom = latitude_for(seed)
    spec = WorldSpec(seed=seed, width=width, height=height,
                     lat_top=lat_top, lat_bottom=lat_bottom)
    return build_world(spec)


def _render_world_sheet(world, scale, title, plate, mode, *,
                        verbose=True, started=None, paper_cache=None):
    t1 = time.perf_counter()
    seed = world.spec.seed
    namer = Namer(seed)
    page, labels, view = compose(world, namer, scale=scale or None, title=title,
                                 plate=plate, mode=mode, paper_cache=paper_cache)
    if verbose:
        terrain = f"terrain {t1 - started:5.1f}s" if started is not None else "terrain reused"
        print(f"  seed {seed:>5}  {terrain}  ink {time.perf_counter() - t1:5.1f}s  "
              f"{page.width}x{page.height}")
    return view, namer, page, labels


def _title_for(seed: int, override: str | None = None) -> str:
    """The country's name, drawn once and carried everywhere.

    The cartouche, the contents, the gazetteer and the index must all print the
    same name.  Drawing it twice from the same generator gives two different
    names, because the generator has advanced in between -- so it is drawn here,
    once, and passed down.
    """
    if override:
        return override
    namer = Namer(seed)
    return namer.title(namer.cultures[0])


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="atlas",
        description="Generate fictional continents and draw them as antique sheets.",
    )
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=str, default=None,
                    help="a range, e.g. 1-8, or a comma list 3,7,11")
    ap.add_argument("--width", type=int, default=1400, help="terrain grid width")
    ap.add_argument("--height", type=int, default=950, help="terrain grid height")
    ap.add_argument("--scale", type=int, default=0,
                    help="output pixels per grid cell (0 = sized to the plate)")
    ap.add_argument("--title", type=str, default=None)
    ap.add_argument("--out", type=str, default=None, help="output PNG path")
    ap.add_argument("--outdir", type=str, default="out", help="directory for output")
    ap.add_argument("--book", type=str, default=None,
                    help="bind the plates into a book PDF at this path")
    ap.add_argument("--pdf", type=str, default=None, help="alias for --book")
    ap.add_argument("--gallery", action="store_true", help="write an index.html gallery")
    ap.add_argument("--viewer", action="store_true", help="write viewer.html, places.json and rivers.json")
    ap.add_argument("--political", action="store_true",
                    help="also draw a political plate for every world")
    ap.add_argument("--ancient", action="store_true",
                    help="also draw the same country as it stood a century earlier")
    ap.add_argument("--climate", action="store_true",
                    help="also draw a thematic plate of rainfall and isotherms")
    ap.add_argument("--engraved", action="store_true",
                    help="also draw the country as pure line work, without shading")
    ap.add_argument("--trade", action="store_true",
                    help="also draw simulated overland trade routes between towns and ports")
    args = ap.parse_args(argv)
    target = args.book or args.pdf

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    seeds = _parse_seeds(args.seeds) if args.seeds else [args.seed]

    sheets = []
    cards = []
    viewer_items = []
    river_items = []
    modes = ["physical", *(mode for mode in PLATE_MODES if mode != "physical" and getattr(args, mode))]
    n_plates = len(seeds) * len(modes)
    counter = [0]

    def next_plate():
        counter[0] += 1
        return f"PLATE {roman(counter[0])}" if n_plates > 1 else None

    for seed in seeds:
        name = _title_for(seed, args.title if len(seeds) == 1 else None)
        started = time.perf_counter()
        world = _world_for_seed(seed, args.width, args.height)
        paper_cache = {} if len(modes) > 1 else None
        plates = []
        book_plates = {}
        for mode in modes:
            number = next_plate()
            mode_view, _, image, mode_labels = _render_world_sheet(
                world, args.scale, name, number, mode, paper_cache=paper_cache,
                started=started if mode == "physical" else None)
            suffix = "" if mode == "physical" else f"_{mode}"
            path = outdir / f"atlas_{seed:04d}{suffix}.png"
            if mode == "physical":
                if args.out and len(seeds) == 1:
                    path = Path(args.out)
                view, labels, page = mode_view, mode_labels, image
            image.save(path)
            print(f"  -> {path}")
            layer, prefix, description = PLATE_MODES[mode]
            if target:
                key = f"{prefix}_" if prefix else ""
                book_plates.update({f"{key}page": image, f"{key}plate": number})
            plates.append((path, mode, layer, description, number))

        feats = features.measure(view, labels)
        city_page = city.plan(view, feats, name, seed=seed)
        if city_page is not None:
            cpath = outdir / f"atlas_{seed:04d}_city.png"
            city_page.save(cpath)
            print(f"  -> {cpath}")
        if target or args.gallery or args.viewer:
            title, subtitle, paras = gazetteer.describe(view, labels, name, feats)
        ents = gazetteer.entries(view, labels, feats) if target or args.viewer else []
        trip = journey.plan(view, feats) if target else None
        jr = journey.text(trip, view, feats, name) if trip else None
        route_map = journey.route_map(view, trip, book.PAGE) if trip else None
        if target:
            sec_page = section.page(book.PAGE, view, feats, name)
            sheets.append(dict(seed=seed, city=city_page, **book_plates,
                               title=title, subtitle=subtitle, paras=paras, labels=labels,
                               entries=ents, journey=jr, route_map=route_map, sections=sec_page,
                               stats=dict(river=int(round(max((r.length_km for r in feats.rivers),
                                                              default=0))))))
        if args.gallery:
            cards.extend((_asset_url(path, outdir), title if mode == "physical" else f"{title} — {layer}",
                          subtitle, paras if mode == "physical" else [desc])
                         for path, mode, layer, desc, _ in plates)
        if args.viewer:
            layers = [dict(image=_asset_url(path, outdir), mode=mode, name=layer, plate=number or "")
                      for path, mode, layer, _, number in plates]
            places = web.place_index(seed, view.height.shape, page.size, page.info["map_box"], labels, ents)
            viewer_items.append(dict(seed=seed, title=title, subtitle=subtitle, paras=paras,
                                     layers=layers, places=places))
            river_items.append(dict(seed=seed, title=title, grid=view.height.shape[::-1],
                                    km_per_cell=features.cell_km(view),
                                    named=[asdict(river) for river in feats.rivers],
                                    reaches=[asdict(reach) for reach in view.river_network().reaches]))

    if args.gallery:
        _write_gallery(outdir / "index.html", cards)
        print(f"  -> {outdir / 'index.html'}")

    if args.viewer:
        vp = outdir / "viewer.html"
        vp.write_text(web.viewer_html(viewer_items), encoding="utf-8")
        index = outdir / "places.json"
        index.write_text(json.dumps({"version": 1, "countries": viewer_items}, ensure_ascii=False,
                                    indent=2), encoding="utf-8")
        river_path = outdir / "rivers.json"
        river_path.write_text(json.dumps({"version": 1, "countries": river_items}, ensure_ascii=False),
                              encoding="utf-8")
        print(f"  -> {vp}")
        print(f"  -> {index}")
        print(f"  -> {river_path}")

    if target:
        pages = _assemble_book(sheets, seeds)
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        pages[0].save(target, "PDF", resolution=150.0, save_all=True,
                      append_images=pages[1:])
        print(f"  -> {target}  ({len(pages)} pages)")

    return 0


def _plate_count(sheets) -> int:
    """How many plates the book actually contains, not how many countries."""
    prefixes = [prefix for _, prefix, _ in PLATE_MODES.values() if prefix]
    return sum(1 + sum(sheet.get(f"{prefix}_page") is not None for prefix in prefixes)
               for sheet in sheets)


def _assemble_book(sheets, seeds):
    """Bind plates, surveys, dictionaries and an index into one volume.

    Folios have to be known before the contents and the index can be set, so
    the body is laid out first and only then wrapped in its front and back
    matter.  Every name the index lists points at the page where the
    dictionary actually describes it.
    """
    size = book.PAGE
    n_plates = _plate_count(sheets)

    contents = []
    index = {}
    body = []
    folio = 3                                   # title, colophon, contents

    if sheets:
        countries = []
        for sh in sheets:
            lt, lb = latitude_for(sh["seed"])
            countries.append(dict(seed=sh["seed"], lat_top=lt, lat_bottom=lb,
                                  name=sh["title"]))
        folio += 1
        contents.append(("", "The known world", folio))
        body.append(book.place_plate(worldmap.page((3600, 1950), countries)))

    if len(sheets) > 1:
        folio += 1
        contents.append(("", compare.TITLE, folio))
        cmp_countries = [dict(c, river=sh.get("stats", {}).get("river", 0))
                         for c, sh in zip(countries, sheets)]
        body.append(compare.stamp_folio(compare.page(size, cmp_countries), folio))

    for sheet in sheets:
        folio += 1
        contents.append((sheet["plate"] or "", sheet["title"], folio))
        body.append(book.place_plate(sheet["page"]))
        if sheet.get("pol_page") is not None:
            folio += 1
            contents.append((sheet["pol_plate"] or "",
                             sheet["title"] + " — political", folio))
            body.append(book.place_plate(sheet["pol_page"]))
        if sheet.get("anc_page") is not None:
            folio += 1
            contents.append((sheet["anc_plate"] or "",
                             sheet["title"] + " — as it stood a century earlier", folio))
            body.append(book.place_plate(sheet["anc_page"]))
        if sheet.get("cli_page") is not None:
            folio += 1
            contents.append((sheet["cli_plate"] or "",
                             sheet["title"] + " — rainfall and temperature", folio))
            body.append(book.place_plate(sheet["cli_page"]))

        if sheet.get("eng_page") is not None:
            folio += 1
            contents.append((sheet["eng_plate"] or "",
                             sheet["title"] + " \u2014 engraved in pure line", folio))
            body.append(book.place_plate(sheet["eng_page"]))

        if sheet.get("trd_page") is not None:
            folio += 1
            contents.append((sheet["trd_plate"] or "", sheet["title"] + " — overland trade", folio))
            body.append(book.place_plate(sheet["trd_page"]))

        cpage = sheet.get("city")
        if cpage is not None:
            folio += 1
            contents.append(("", sheet["title"] + " — the capital", folio))
            body.append(city.stamp_folio(cpage.copy(), folio))

        folio += 1
        contents.append(("", sheet["title"] + " — a survey", folio))
        body.append(gazetteer.text_page(sheet["title"], sheet["subtitle"], sheet["paras"],
                                        size=size, folio=folio,
                                        seed=sum(ord(c) for c in sheet["title"]) % 1000))

        ents = sheet.get("entries") or []
        if ents:
            pages, page_of = gazetteer.entry_pages(size, sheet["title"], ents,
                                                   start_folio=folio + 1)
            first = folio + 1
            contents.append(("", sheet["title"] + " — gazetteer", first))
            for name, idx in page_of.items():
                # One key per name, whatever case the label was drawn in.
                index.setdefault(name.title(), str(first + idx))
            body.extend(pages)
            folio += len(pages)

        jr = sheet.get("journey")
        if jr is not None:
            folio += 1
            contents.append(("", sheet["title"] + " \u2014 a journey across it", folio))
            body.append(gazetteer.text_page(*jr, size=size, folio=folio,
                                            figure=sheet.get("route_map")))

        sec_page = sheet.get("sections")
        if sec_page is not None:
            folio += 1
            contents.append(("", sheet["title"] + " \u2014 sections across it", folio))
            body.append(section.stamp_folio(sec_page.copy(), folio))

        num = (sheet["plate"] or "").replace("PLATE ", "") or "I"
        for lb in sheet["labels"]:
            index.setdefault(lb.text.title(), num)

    pages = [book.title_page(size, "Terra Ficta", "countries that were never surveyed",
                             roman(1800 + (seeds[0] % 99)), n_plates),
             book.colophon_page(size, COLOPHON),
             book.contents_page(size, contents)]
    pages.extend(body)

    entries = sorted(index.items(), key=lambda kv: kv[0].lower())
    pages.extend(book.index_pages(size, entries, start_folio=len(pages) + 1))
    return pages


def _parse_seeds(text: str):
    seeds = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            seeds.extend(range(int(lo), int(hi) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def _asset_url(path: Path, parent: Path):
    try:
        return quote(Path(os.path.relpath(path.resolve(), parent.resolve())).as_posix())
    except ValueError:  # Windows files on different drives have no relative path.
        return path.resolve().as_uri()


def _write_gallery(path: Path, cards):
    rows = []
    for img_path, title, subtitle, paras in cards:
        rows.append(f"""
    <figure>
      <a href="{html.escape(img_path)}"><img src="{html.escape(img_path)}" alt="{html.escape(title)}"></a>
      <figcaption>
        <h2>{html.escape(title)}</h2>
        <p class="sub">{html.escape(subtitle)}</p>
        <p>{html.escape(paras[0])}</p>
      </figcaption>
    </figure>""")

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Atlas</title>
<style>
  :root {{ --paper:#efe7d3; --ink:#2e2620; --soft:#5b4e42; }}
  body {{ margin:0; background:#1d1a17; color:var(--ink);
         font-family: Georgia, 'Times New Roman', serif; }}
  header {{ padding:64px 24px 32px; text-align:center; color:#e8dfc9; }}
  header h1 {{ font-size:clamp(28px,4vw,52px); letter-spacing:.18em;
               text-transform:uppercase; margin:0 0 12px; font-weight:400; }}
  header p {{ color:#9d9184; font-style:italic; margin:0; }}
  main {{ max-width:1100px; margin:0 auto; padding:24px 24px 96px; }}
  figure {{ margin:0 0 72px; background:var(--paper); padding:14px 14px 4px;
            box-shadow:0 18px 50px rgba(0,0,0,.45); }}
  figure img {{ width:100%; display:block; }}
  figcaption {{ padding:22px 20px 26px; }}
  figcaption h2 {{ margin:0 0 4px; font-weight:400; letter-spacing:.12em;
                   text-transform:uppercase; font-size:20px; }}
  .sub {{ margin:0 0 14px; color:var(--soft); font-style:italic; font-size:15px; }}
  figcaption p {{ line-height:1.65; margin:0; font-size:16px; }}
</style>
</head>
<body>
  <header>
    <h1>Atlas</h1>
    <p>countries that were never surveyed</p>
  </header>
  <main>{''.join(rows)}
  </main>
</body>
</html>
"""
    path.write_text(doc, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
