"""A self-contained, offline viewer for the atlas's aligned PNG sheets."""

from __future__ import annotations

import json


def place_index(seed, shape, page_size, map_box, labels, entries):
    """Match the physical sheet's features to their entries and image positions."""
    hh, ww = shape
    pw, ph = page_size
    left, top, right, bottom = map_box
    by_name = {(entry.kind, entry.head.casefold()): entry.text for entry in entries}
    provinces = {label.prov: label.text.title() for label in labels if label.kind == "region"}
    places = []
    for label in labels:
        kind = "province" if label.kind == "region" else "sea" if label.kind == "water" else label.kind
        name = label.text.title()
        if not (0 <= label.x < ww and 0 <= label.y < hh):
            continue
        entry = by_name.get((kind, name.casefold()), "")
        places.append(dict(
            id=f"{seed}:{kind}:{label.x:g}:{label.y:g}:{name.casefold()}",
            name=name, kind=kind, province=provinces.get(label.prov, ""),
            x=label.x, y=label.y,
            u=(left + (right - left) * label.x / ww) / pw,
            v=(top + (bottom - top) * label.y / hh) / ph,
            entry=entry, capital=label.capital, printed=label.drawn,
        ))
    return sorted(places, key=lambda place: place["name"].casefold())


def viewer_html(countries):
    """Embed the search data so file:// works without fetching places.json."""
    data = json.dumps(countries, ensure_ascii=False).replace("<", r"\u003c")
    return _VIEWER.replace("__ATLAS_DATA__", data)


_VIEWER = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Terra Ficta Atlas</title>
<link rel="icon" href="data:,">
<style>
  :root { color-scheme: dark; --ink:#f3e9d3; --muted:#c1ac94; --night:#17140f;
          --panel:#251f18; --line:#594c3b; --gold:#e5bb79; }
  * { box-sizing:border-box; }
  body { margin:0; height:100vh; height:100dvh; overflow:hidden;
         display:grid; grid-template-columns:305px minmax(0,1fr);
         color:var(--ink); background:var(--night); font:15px Georgia,serif; }
  aside { background:var(--panel); padding:22px; overflow:auto; border-right:1px solid var(--line); }
  h1 { margin:0 0 20px; font:400 27px Georgia,serif; letter-spacing:.085em; }
  label { display:block; margin:12px 0 5px; font-size:13px; color:var(--muted); }
  select, input, button { color:inherit; background:#30271d; border:1px solid var(--line);
                         border-radius:4px; font:inherit; }
  select, input { width:100%; padding:9px; }
  button { cursor:pointer; }
  button:hover { background:#403327; }
  select:focus-visible, input:focus-visible, button:focus-visible { outline:2px solid var(--gold); }
  #results { display:grid; gap:4px; margin:8px 0 16px; max-height:225px; overflow-y:auto; }
  #results button { text-align:left; padding:8px 9px; }
  #results button[aria-pressed=true] { border-color:var(--gold); }
  small { display:block; margin-top:4px; color:var(--muted); }
  #status { margin:5px 0 0; color:var(--muted); font-size:13px; }
  #detail { padding-top:14px; border-top:1px solid var(--line); }
  #detail h2 { margin:0; font:400 21px Georgia,serif; }
  #detail p { margin:8px 0 0; line-height:1.53; }
  main { height:100%; position:relative; overflow:hidden; }
  #stage { position:absolute; inset:0; overflow:hidden; cursor:grab; touch-action:none; }
  #stage.drag { cursor:grabbing; }
  #plate { position:absolute; top:50%; left:50%; transform-origin:center;
           max-width:none; user-select:none; -webkit-user-drag:none;
           box-shadow:0 20px 70px rgba(0,0,0,.55); }
  #pin { position:absolute; z-index:1; width:21px; height:21px; border:2px solid #fff2d6;
         border-radius:100%; background:#982f27b0; transform:translate(-50%,-50%);
         box-shadow:0 0 0 2px #4a1b16; pointer-events:none; }
  .zoom { position:absolute; top:16px; right:16px; display:flex; gap:7px; }
  .zoom button { padding:6px 10px; min-width:35px; }
  #caption { position:absolute; bottom:0; left:0; margin:0; padding:9px 14px;
             color:var(--muted); background:var(--night); pointer-events:none; }
  @media (max-width:700px) {
    body { grid-template-columns:1fr; grid-template-rows:minmax(220px,55vh) minmax(0,1fr); }
    main { grid-row:1; }
    aside { grid-row:2; border-right:0; border-top:1px solid var(--line); padding:14px 18px; }
    h1 { margin:0 0 8px; font-size:21px; }
  }
</style>
</head>
<body>
  <aside>
    <h1>Terra Ficta</h1>
    <label for="country">Country</label>
    <select id="country"></select>
    <label for="layer">Map</label>
    <select id="layer"></select>
    <label for="search">Search the gazetteer</label>
    <input id="search" type="search" placeholder="Place name" autocomplete="off" spellcheck="false">
    <p id="status" role="status"></p>
    <div id="results" aria-label="Matching places"></div>
    <article id="detail" aria-live="polite">
      <h2 id="head"></h2>
      <small id="meta"></small>
      <p id="entry"></p>
    </article>
  </aside>
  <main>
    <div id="stage"><img id="plate" alt="" draggable="false"><span id="pin" hidden></span></div>
    <div class="zoom">
      <button id="in" type="button" aria-label="Zoom in">+</button>
      <button id="out" type="button" aria-label="Zoom out">&minus;</button>
      <button id="fit" type="button">Fit</button>
    </div>
    <p id="caption" role="status"></p>
  </main>
<script>
const countries = __ATLAS_DATA__;
const byId = id => document.getElementById(id);
const countrySelect = byId('country'), layerSelect = byId('layer'), search = byId('search');
const stage = byId('stage'), img = byId('plate'), pin = byId('pin'), results = byId('results');
let country, selected, pendingFit = false, pendingFocus = false;
let scale = 1, base = 1, tx = 0, ty = 0;
let drag = null;

function apply() {
  img.style.transform = `translate(-50%, -50%) translate(${tx}px, ${ty}px) scale(${scale})`;
  pin.hidden = !selected || !img.naturalWidth;
  if (!pin.hidden) {
    pin.style.left = `calc(50% + ${tx + (selected.u - 0.5) * img.naturalWidth * scale}px)`;
    pin.style.top = `calc(50% + ${ty + (selected.v - 0.5) * img.naturalHeight * scale}px)`;
  }
}
function fit() {
  if (!img.naturalWidth) return;
  base = Math.min(stage.clientWidth * 0.94 / img.naturalWidth,
                  stage.clientHeight * 0.94 / img.naturalHeight);
  scale = base; tx = 0; ty = 0; apply();
}
function zoom(factor, x = 0, y = 0) {
  const next = Math.max(base * 0.6, Math.min(scale * factor, base * 12));
  tx = x - (x - tx) * (next / scale);
  ty = y - (y - ty) * (next / scale);
  scale = next; apply();
}
function focusPlace() {
  if (!selected || !img.naturalWidth || !img.complete) return;
  scale = Math.max(scale, base * 2.5);
  tx = (0.5 - selected.u) * img.naturalWidth * scale;
  ty = (0.5 - selected.v) * img.naturalHeight * scale;
  pendingFocus = false;
  apply();
}
function showLayer() {
  const layer = country.layers[layerSelect.selectedIndex];
  if (!layer) return;
  img.alt = `${country.title} · ${layer.name}`;
  byId('caption').textContent = [layer.plate, layer.name].filter(Boolean).join(' · ');
  if (img.getAttribute('src') !== layer.image) img.src = layer.image;
  else if (pendingFit && img.complete) { pendingFit = false; fit(); }
}
img.addEventListener('load', () => {
  if (pendingFit) { pendingFit = false; fit(); }
  if (pendingFocus) focusPlace();
  apply();
});
img.addEventListener('error', () => {
  pin.hidden = true;
  byId('caption').textContent = 'Could not open this map image.';
});
function option(select, label, value) {
  const el = document.createElement('option');
  el.textContent = label; el.value = value; select.append(el);
}
function details(place) {
  byId('head').textContent = place ? place.name : country.title;
  byId('meta').textContent = place
    ? [place.capital ? 'seat of government' : place.kind,
       place.kind === 'province' ? '' : place.province].filter(Boolean).join(' · ')
    : country.subtitle;
  byId('entry').textContent = place
    ? (place.entry || 'No description is recorded for this place.')
    : country.paras[0] || '';
}
function showResults() {
  const query = search.value.trim().toLowerCase();
  const entries = country.places.filter(p => query
    ? p.name.toLowerCase().includes(query)
    : p.capital);
  results.replaceChildren();
  byId('status').textContent = query
    ? (entries.length ? `${entries.length} match${entries.length === 1 ? '' : 'es'}` : 'No places found.')
    : (entries.length ? 'Seats of government' : '');
  for (const p of entries) {
    const item = document.createElement('button');
    item.type = 'button';
    item.setAttribute('aria-pressed', String(selected?.id === p.id));
    item.textContent = p.name;
    const meta = document.createElement('small');
    meta.textContent = [p.kind, p.kind === 'province' ? '' : p.province].filter(Boolean).join(' · ');
    item.append(meta);
    item.addEventListener('click', () => {
      selected = p; pendingFocus = true;
      details(p); focusPlace();
      for (const other of results.children) other.setAttribute('aria-pressed', String(other === item));
    });
    results.append(item);
  }
}
function showCountry(lastLayer = false) {
  country = countries[countrySelect.selectedIndex];
  if (!country) return;
  pendingFit = true;
  pendingFocus = false;
  selected = null;
  pin.hidden = true;
  search.value = '';
  layerSelect.replaceChildren();
  country.layers.forEach(l => option(layerSelect, l.name, l.mode));
  if (lastLayer) layerSelect.selectedIndex = country.layers.length - 1;
  details(null); showResults(); showLayer();
}
countrySelect.addEventListener('change', () => showCountry());
layerSelect.addEventListener('change', showLayer);
search.addEventListener('input', showResults);
search.addEventListener('keydown', e => {
  if (e.key === 'Enter') results.querySelector('button')?.click();
});
stage.addEventListener('wheel', e => {
  e.preventDefault();
  const r = stage.getBoundingClientRect();
  zoom(Math.exp(-e.deltaY * 0.0016), e.clientX - r.left - r.width / 2,
       e.clientY - r.top - r.height / 2);
}, {passive:false});
stage.addEventListener('pointerdown', e => {
  if (e.button !== 0) return;
  stage.setPointerCapture(e.pointerId);
  drag = [e.clientX, e.clientY];
  stage.classList.add('drag');
});
stage.addEventListener('pointermove', e => {
  if (!drag) return;
  tx += e.clientX - drag[0]; ty += e.clientY - drag[1];
  drag = [e.clientX, e.clientY]; apply();
});
stage.addEventListener('lostpointercapture', () => {
  drag = null; stage.classList.remove('drag');
});
byId('in').onclick = () => zoom(1.35);
byId('out').onclick = () => zoom(1 / 1.35);
byId('fit').onclick = fit;
window.addEventListener('keydown', e => {
  if (!country || e.altKey || e.ctrlKey || e.metaKey || e.target.matches?.('input,select,button')) return;
  const step = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
  if (!step) return;
  e.preventDefault();
  const next = layerSelect.selectedIndex + step;
  if (next >= 0 && next < country.layers.length) {
    layerSelect.selectedIndex = next; showLayer();
  } else if (countries.length === 1) {
    layerSelect.selectedIndex = (next + country.layers.length) % country.layers.length;
    showLayer();
  } else {
    countrySelect.selectedIndex = (countrySelect.selectedIndex + step + countries.length) % countries.length;
    showCountry(step < 0);
  }
});
window.addEventListener('resize', () => { fit(); if (selected) focusPlace(); });
countries.forEach((c, i) => option(countrySelect, c.title, i));
showCountry();
</script>
</body>
</html>
"""
